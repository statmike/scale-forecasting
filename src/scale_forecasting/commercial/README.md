# `commercial` (`src/scale_forecasting/commercial/`)

This subpackage implements retail commercial optimization solvers built on sparse Mixed-Integer Linear Program (MILP) formulations. It turns probabilistic demand forecasts and price elasticities into executable markdown clearance schedules, vendor contract allocations, and assortment rationalization plans.

```mermaid
flowchart TD
    M3["contracts.py"] --> M4["elasticity_priors.py"]

    subgraph Solvers["Sparse MILP Solvers"]
        direction TB
        M0["assortment.py"]
        M1["clearance_markdown.py"]
        M2["contract_volume.py"]
        M0 ~~~ M1 ~~~ M2
    end

    subgraph Reporting["Visualization"]
        direction TB
        M5["plots.py"]
    end

    M3 --> Solvers & Reporting
    M4 --> Solvers
    Solvers & Reporting --> INIT["__init__.py (Public Facade)"]
```

## Modules in This Subpackage

These seven modules separate shared result schemas and elasticity/risk priors from each sparse MILP solver:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade re-exporting clearance markdown, vendor contract volume, assortment solvers, and plotting helpers. |
| [`assortment.py`](./assortment.py) | Sparse MILP optimizer for assortment rationalization and Stock Keeping Unit (SKU) delisting demand transference. |
| [`clearance_markdown.py`](./clearance_markdown.py) | Sparse MILP optimizer for lifecycle markdown ladders, perishable expiry, and warehouse space reclamation. |
| [`contract_volume.py`](./contract_volume.py) | Sparse MILP optimizer for vendor contract volumes, Take-or-Pay minimums, and tiered rebate ladders. |
| [`contracts.py`](./contracts.py) | Shared input schemas and immutable result dataclasses across all commercial optimizers. |
| [`elasticity_priors.py`](./elasticity_priors.py) | Prepares forecast frames, resolves price elasticity and similarity priors, handles hierarchy rollups, and scores Conditional Value at Risk (CVaR). |
| [`plots.py`](./plots.py) | Matplotlib plotting helper for clearance markdown schedules and inventory drawdown trajectories. |
