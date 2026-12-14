# `commercial` (`src/scale_forecasting/commercial/`)

Clearance markdown, vendor contract volume, and assortment optimization — thin facade.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["assortment.py"]
    M1["clearance_markdown.py"]
    M2["contract_volume.py"]
    M3["contracts.py"]
    M4["elasticity_priors.py"]
    M5["plots.py"]
    M3 --> M0
    M3 --> M1
    M3 --> M2
    M3 --> M4
    M3 --> M5
    M4 --> M0
    M4 --> M1
    M4 --> M2
    M0 --> INIT
    M1 --> INIT
    M2 --> INIT
    M5 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Clearance markdown, vendor contract volume, and assortment optimization — thin facade. |
| [`assortment.py`](./assortment.py) | Assortment rationalization & demand transference sparse MILP optimizer. |
| [`clearance_markdown.py`](./clearance_markdown.py) | Lifecycle markdown & perishable clearance sparse MILP optimizer. |
| [`contract_volume.py`](./contract_volume.py) | Vendor contract volume & tiered rebate sparse MILP optimizer. |
| [`contracts.py`](./contracts.py) | Clearance, contract volume, and assortment schemas and result dataclasses. |
| [`elasticity_priors.py`](./elasticity_priors.py) | Forecast frame preparation, price elasticity & similarity resolution, hierarchy rollup, and CVaR. |
| [`plots.py`](./plots.py) | Clearance markdown schedule plotting helper. |
