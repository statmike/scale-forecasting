# `gke` (`src/scale_forecasting/gke/`)

Google Kubernetes Engine submitter (Indexed Job + KubeRay) — thin facade over ``gke``.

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

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Google Kubernetes Engine submitter (Indexed Job + KubeRay) — thin facade over ``gke``. |
| [`cluster_api.py`](./cluster_api.py) | GKE Container API cluster CRUD and LRO wait helpers. |
| [`k8s_api.py`](./k8s_api.py) | Kubernetes REST API client for Jobs, Deployments, Services, Secrets, and Pods. |
| [`manifests.py`](./manifests.py) | Kubernetes Indexed Job, Ray Deployment/Service, and GKE cluster JSON specs. |
| [`plan.py`](./plan.py) | GKE job plan, accelerator mappings, and cluster naming. |
| [`submit.py`](./submit.py) | GKE submit orchestrator with isolated cleanup, failover walk, and CLI. |
