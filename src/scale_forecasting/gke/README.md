# `gke` (`src/scale_forecasting/gke/`)

This subpackage submits and manages forecasting workloads on Google Kubernetes Engine (GKE) in both Indexed Job (`gke_mode="job"`) and KubeRay (`gke_mode="ray"`) modes. It keeps cluster and manifest specifications pure so dry-run planners can render pod topologies offline while the launcher handles failover and cleanup on live clusters.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["cluster_api.py"]
    M1["k8s_api.py"]
    M2["manifests.py"]
    M3["plan.py"]
    M4["submit.py"]
    M0 --> M1
    M0 --> M4
    M1 --> M4
    M2 --> M0
    M2 --> M4
    M3 --> M0
    M3 --> M1
    M3 --> M2
    M3 --> M4
    M4 --> INIT
```

## Modules in This Subpackage

These six modules separate pure Kubernetes manifest planning from GKE Container API and Kubernetes REST execution:

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Public facade exporting the GKE Indexed Job and KubeRay planner, manifest builders, and submitter. |
| [`cluster_api.py`](./cluster_api.py) | GKE Container API client for cluster Create, Read, Update, and Delete (CRUD) and Long-Running Operation (LRO) waits. |
| [`k8s_api.py`](./k8s_api.py) | Direct Kubernetes REST API client managing Jobs, Deployments, Services, Secrets, and Pod status reads. |
| [`manifests.py`](./manifests.py) | Pure JSON builders for Kubernetes Indexed Jobs, Ray Deployments/Services, and GKE cluster node pools. |
| [`plan.py`](./plan.py) | Pure GKE job plan resolving pod counts, GPU accelerator mappings, and deterministic cluster names. |
| [`submit.py`](./submit.py) | Orchestrates GKE submission with regional capacity failover, isolated resource cleanup, and the CLI entrypoint. |
