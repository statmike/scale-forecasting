# `inventory` (`src/scale_forecasting/inventory/`)

Multi-SKU portfolio inventory, pre-pack allocation, and store rebalancing — thin facade.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Multi-SKU portfolio inventory, pre-pack allocation, and store rebalancing — thin facade. |
| [`contracts.py`](./contracts.py) | Inventory, pre-pack, and rebalancing column schemas and result dataclasses. |
| [`frontier.py`](./frontier.py) | Efficient budget/service-level frontier sweep and plotting. |
| [`lot_sizing.py`](./lot_sizing.py) | Sparse discrete MOQ, case-pack, and fixed-order-cost MILP solver (P0-25). |
| [`policy_inputs.py`](./policy_inputs.py) | Normal-loss primitives, SKU parameter resolution, and copula trajectory extraction. |
| [`portfolio.py`](./portfolio.py) | Multi-SKU constrained Newsvendor / CVaR portfolio optimizer (1D Lagrange + discrete MILP). |
| [`prepacks.py`](./prepacks.py) | Compositional simplex size-curve estimation, leaf filtering, and integer pre-pack MILP. |
| [`rebalancing.py`](./rebalancing.py) | Lateral store-to-store inventory rebalancing sparse MILP. |
