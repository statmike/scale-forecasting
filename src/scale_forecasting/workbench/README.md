# `workbench` (`src/scale_forecasting/workbench/`)

This subpackage assembles the Forecaster Workbench mixins shared across `Forecaster`, `PlaygroundRun`, and `BakeOff`. Splitting diagnostics, prescriptive solvers, similarity, and reporting into focused mixins keeps the top-level SDK classes lean while exposing one consistent analytical API locally and over BigQuery runs.

```mermaid
flowchart TD
    subgraph Core["1. Core Analytical & Prescriptive Mixins"]
        M0["diagnostics_mixin.py<br/>FVA · bias · decay · scenarios"]
        M4["prescriptive_mixin.py<br/>THieF · goal-seek · elasticity · NPI"]
        M1["optimization_mixin.py<br/>ACI · copula · inventory · pricing"]
    end

    WB["2. WorkbenchMixin + reporting_mixin.py<br/>Anomalies · HTML report · S&OP · chat"]

    PG1["3. playground_similarity.py<br/>7-lens similarity & substitutes"]
    PG2["4. playground_commercial.py<br/>Clearance · contracts · assortment"]

    INIT["5. __init__.py<br/>WorkbenchMixin & PlaygroundWorkbenchMixin"]

    M0 & M4 & M1 --> WB
    WB --> PG1 --> PG2 --> INIT
```

## Modules in This Subpackage

These seven files organize the workbench methods by domain so each mixin depends only on its underlying pure subpackage:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Composes `WorkbenchMixin` and `PlaygroundWorkbenchMixin` from the domain mixins below. |
| [`diagnostics_mixin.py`](./diagnostics_mixin.py) | Binds Forecast Value Added (FVA), horizon decay, Trigg bias, temporal rollups, inventory policy, and scenario simulations. |
| [`optimization_mixin.py`](./optimization_mixin.py) | Binds Adaptive Conformal Inference (ACI), copula trajectories, tail risk, portfolio inventory, pricing optimization, and realized scoring. |
| [`playground_commercial.py`](./playground_commercial.py) | Binds offline clearance markdown, contract volume, assortment delisting, pre-pack, and rebalancing solvers onto `PlaygroundRun`. |
| [`playground_similarity.py`](./playground_similarity.py) | Binds 7-lens similarity, analog clustering, launch matching, and substitute search onto `PlaygroundRun`. |
| [`prescriptive_mixin.py`](./prescriptive_mixin.py) | Binds Temporal Hierarchies (THieF), Goal-Seek target allocation, `@monotone`, promo elasticity, and New Product Introduction (NPI) cold-start transfer. |
| [`reporting_mixin.py`](./reporting_mixin.py) | Binds anomaly/change-point detection, exception queues, HTML report export, Sales and Operations Planning (S&OP) summaries, and BigQuery `DataAgent` chat. |
