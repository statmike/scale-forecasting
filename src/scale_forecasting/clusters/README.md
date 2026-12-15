# `clusters` (`src/scale_forecasting/clusters/`)

This subpackage owns pure cluster naming, label contracts, and shared cluster-bracket specifications for managed cloud clusters. Keeping specifications free of cloud client imports lets dry-run planners and tests validate cluster shapes offline.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["ray_spec.py"]
    M0 --> INIT
```

## Modules in This Subpackage

These two files define the managed-cluster specification contract and public exports:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade for managed cluster naming, labels, and shared-cluster specifications. |
| [`ray_spec.py`](./ray_spec.py) | Layer-1 leaf defining pure Vertex AI Ray cluster labels, deterministic naming, and spec value objects. |
