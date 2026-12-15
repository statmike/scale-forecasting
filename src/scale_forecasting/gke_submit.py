"""Google Kubernetes Engine submitter (Indexed Job + KubeRay) — thin facade over ``gke``."""

from __future__ import annotations

from types import SimpleNamespace as _SimpleNamespace

from . import staging as staging
from .code_delivery import (
    RAY_GKE_BOOTSTRAP_CODE as RAY_GKE_BOOTSTRAP_CODE,
)
from .code_delivery import (
    RAY_GKE_WORKER_BOOTSTRAP_CODE as RAY_GKE_WORKER_BOOTSTRAP_CODE,
)
from .code_delivery import (
    VERTEX_BOOTSTRAP_CODE as VERTEX_BOOTSTRAP_CODE,
)
from .gke.cluster_api import authorized_session as _authorized_session
from .gke.cluster_api import create_gke_cluster, delete_gke_cluster, get_gke_cluster
from .gke.cluster_api import wait_gke_operation as _wait_gke_operation
from .gke.k8s_api import GkeK8sClient, k8s_job_state, resolve_gke_candidates
from .gke.manifests import (
    build_gke_cluster_spec,
    build_k8s_indexed_job_manifest,
    build_k8s_ray_manifests,
    build_kuberay_cluster_manifest,
    build_ray_auth_secret_manifest,
)
from .gke.manifests import pod_env_items as _pod_env_items
from .gke.manifests import pod_node_selector as _pod_node_selector
from .gke.manifests import pod_resource_requests as _pod_resource_requests
from .gke.manifests import pod_tolerations as _pod_tolerations
from .gke.plan import DEFAULT_BOOT_DISK_GB as _DEFAULT_BOOT_DISK_GB
from .gke.plan import GKE_ACCELERATOR_TYPES as _GKE_ACCELERATOR_TYPES
from .gke.plan import GKE_API as _GKE_API
from .gke.plan import GKE_OP_TIMEOUT_S as _GKE_OP_TIMEOUT_S
from .gke.plan import HTTP_TIMEOUT_S as _HTTP_TIMEOUT_S
from .gke.plan import POLL_INTERVAL_SECONDS as _POLL_INTERVAL_SECONDS
from .gke.plan import WATCHDOG_CHECK_SECONDS as _WATCHDOG_CHECK_SECONDS
from .gke.plan import GkeJobPlan, ephemeral_cluster_name, plan_gke_job
from .gke.plan import ephemeral_cluster_name as _ephemeral_cluster_name
from .gke.submit import build_parser as _build_parser
from .gke.submit import main, submit_gke
from .profiling.source import profile_for_run as profile_for_run
from .quota.demands import preflight_gke as _preflight_gke
from .registry.header import merge_header_telemetry as merge_header_telemetry
from .registry.jobs import update_job as update_job

quota = _SimpleNamespace(preflight_gke=_preflight_gke)

__all__ = [
    "_DEFAULT_BOOT_DISK_GB",
    "_GKE_ACCELERATOR_TYPES",
    "_GKE_API",
    "_GKE_OP_TIMEOUT_S",
    "_HTTP_TIMEOUT_S",
    "_POLL_INTERVAL_SECONDS",
    "_WATCHDOG_CHECK_SECONDS",
    "GkeJobPlan",
    "GkeK8sClient",
    "_authorized_session",
    "_build_parser",
    "_ephemeral_cluster_name",
    "_pod_env_items",
    "_pod_node_selector",
    "_pod_resource_requests",
    "_pod_tolerations",
    "_wait_gke_operation",
    "build_gke_cluster_spec",
    "build_k8s_indexed_job_manifest",
    "build_k8s_ray_manifests",
    "build_kuberay_cluster_manifest",
    "build_ray_auth_secret_manifest",
    "create_gke_cluster",
    "delete_gke_cluster",
    "ephemeral_cluster_name",
    "get_gke_cluster",
    "k8s_job_state",
    "main",
    "plan_gke_job",
    "resolve_gke_candidates",
    "submit_gke",
]

if __name__ == "__main__":  # pragma: no cover - CLI entry
    main()
