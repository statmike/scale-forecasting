"""Kubernetes Indexed Job, Ray Deployment/Service, and GKE cluster JSON specs."""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING, Any

from ..code_delivery import (
    RAY_GKE_BOOTSTRAP_CODE,
    RAY_GKE_WORKER_BOOTSTRAP_CODE,
    VERTEX_BOOTSTRAP_CODE,
)
from ..resources.catalog import intraop_env_vars, machine_cores, machine_memory_bytes
from ..settings import Settings

if TYPE_CHECKING:
    from collections.abc import Sequence


from .plan import (
    GkeJobPlan,
)


def _pod_resource_requests(plan: GkeJobPlan) -> dict[str, Any]:
    """Compute Kubernetes container `resources` (`requests` / `limits`) that fit inside the node's
    allocatable capacity (pure).

    GKE reserves ~100-400m CPU and ~1-2 GiB RAM per node for kubelet, system daemons, and
    kube-system DaemonSets. Requesting 60% of the node's cores (floored at 1 vCPU) and 60% of node
    memory (floored at 2 GiB) guarantees 1 pod per worker node schedules cleanly without
    `Insufficient cpu` or `Insufficient memory` deadlocks while still triggering Cluster Autoscaler
    / NAP scale-up.
    """
    cores = machine_cores(plan.machine_type) or 4
    mem_bytes = machine_memory_bytes(plan.machine_type) or (8 * 1024**3)
    req_cpu = max(1, int(cores * 0.6))
    req_mem_gi = max(2, int((mem_bytes / (1024**3)) * 0.6))

    requests: dict[str, str] = {
        "cpu": str(req_cpu),
        "memory": f"{req_mem_gi}Gi",
    }
    limits: dict[str, str] = {}
    if plan.accelerator_count > 0:
        requests["nvidia.com/gpu"] = str(plan.accelerator_count)
        limits["nvidia.com/gpu"] = str(plan.accelerator_count)

    res: dict[str, Any] = {"requests": requests}
    if limits:
        res["limits"] = limits
    return res


def _pod_env_items(
    plan: GkeJobPlan,
    *,
    settings: Settings | None = None,
    extra_env: dict[str, str] | None = None,
    extra_env_items: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build the Kubernetes container `env` list for a GKE pod (pure)."""
    threads = (
        plan.resource_plan.slot.cores
        if plan.resource_plan is not None and plan.resource_plan.slot is not None
        else 1
    )
    env_map: dict[str, str] = {
        "SF_PROVISIONED_HARDWARE": plan.hardware,
        "SF_VM_RUNTIME": "gke",
        "JOB_COMPLETION_TOTAL": str(plan.worker_count),
        "SF_VERTEX_JOB_ID": plan.job_name,
        "PYTHONUNBUFFERED": "1",
    }
    if settings is not None:
        env_map["SF_PROJECT_ID"] = settings.project_id
        env_map["SF_DATASET_ID"] = settings.dataset_id
        if settings.registry_dataset_id_override:
            env_map["SF_REGISTRY_DATASET_ID"] = settings.registry_dataset_id_override
        env_map["SF_CONNECTION"] = settings.connection
        env_map["SF_WAREHOUSE_URI"] = settings.warehouse_uri
        env_map["SF_REGION"] = settings.region
    env_map.update(intraop_env_vars(threads))
    if extra_env:
        env_map.update(extra_env)
    items: list[dict[str, Any]] = [{"name": k, "value": str(v)} for k, v in env_map.items()]
    if extra_env_items:
        items.extend(dict(item) for item in extra_env_items)
    return items


def build_ray_auth_secret_manifest(
    plan: GkeJobPlan,
    *,
    token: str,
    labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a short-lived Kubernetes ``v1/Secret`` holding ``RAY_AUTH_TOKEN`` (pure)."""
    secret_name = f"{plan.job_name}-ray-auth"
    merged_labels = {
        "app": "scale-forecasting",
        "managed-by": "scale-forecasting",
        "sf-job": plan.job_name,
        "sf-mode": "ray",
        **(labels or {}),
    }
    return {
        "apiVersion": "v1",
        "kind": "Secret",
        "type": "Opaque",
        "metadata": {
            "name": secret_name,
            "namespace": plan.namespace,
            "labels": merged_labels,
        },
        "stringData": {
            "token": token,
        },
    }


def _ray_auth_secret_env_item(secret_name: str) -> dict[str, Any]:
    """Return a Kubernetes ``env`` entry referencing ``RAY_AUTH_TOKEN`` via ``secretKeyRef``."""
    return {
        "name": "RAY_AUTH_TOKEN",
        "valueFrom": {
            "secretKeyRef": {
                "name": secret_name,
                "key": "token",
            }
        },
    }


def _pod_tolerations(plan: GkeJobPlan) -> list[dict[str, str]]:
    """Standard Kubernetes tolerations for GKE GPU and scale-forecasting node pools (pure)."""
    tolerations = [
        {"key": "scale-forecasting/pool", "operator": "Exists", "effect": "NoSchedule"},
    ]
    if plan.accelerator_count > 0:
        tolerations.append({"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"})
    return tolerations


def _pod_node_selector(plan: GkeJobPlan) -> dict[str, str]:
    """Return GKE ``nodeSelector`` labels when specific accelerator hardware is requested (pure)."""
    if plan.accelerator_count > 0 and plan.accelerator_type:
        return {"cloud.google.com/gke-accelerator": plan.accelerator_type}
    return {}


def build_k8s_indexed_job_manifest(
    plan: GkeJobPlan,
    driver_args: Sequence[str] = (),
    *,
    settings: Settings | None = None,
    labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a Kubernetes ``batch/v1`` Indexed ``Job`` manifest for ``gke_mode="job"`` (pure).

    Kubernetes sets ``JOB_COMPLETION_INDEX`` in ``[0, plan.worker_count - 1]`` on each pod;
    `engines.vertex_engine.resolve_worker_topology` reads ``JOB_COMPLETION_INDEX`` and
    ``JOB_COMPLETION_TOTAL`` to shard series or models across pods without a coordinator node.
    """
    merged_labels = {
        "app": "scale-forecasting",
        "managed-by": "scale-forecasting",
        "sf-job": plan.job_name,
        "sf-mode": "job",
        **(labels or {}),
    }
    container_args = ["--package-uri", plan.package_uri, *driver_args]
    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "tolerations": _pod_tolerations(plan),
        "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory"}}],
        "containers": [
            {
                "name": "worker",
                "image": plan.image_uri,
                "command": ["/opt/venv/bin/python", "-c", VERTEX_BOOTSTRAP_CODE],
                "args": container_args,
                "env": _pod_env_items(plan, settings=settings),
                "resources": _pod_resource_requests(plan),
                "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}],
            }
        ],
    }
    node_sel = _pod_node_selector(plan)
    if node_sel:
        pod_spec["nodeSelector"] = node_sel
    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": plan.job_name,
            "namespace": plan.namespace,
            "labels": merged_labels,
        },
        "spec": {
            "completions": plan.worker_count,
            "parallelism": plan.worker_count,
            "completionMode": "Indexed",
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 3600,
            "template": {
                "metadata": {
                    "labels": merged_labels,
                },
                "spec": pod_spec,
            },
        },
    }


def build_kuberay_cluster_manifest(
    plan: GkeJobPlan,
    *,
    settings: Settings | None = None,
    labels: dict[str, str] | None = None,
    ray_auth_token: str | None = None,
    auth_secret_name: str | None = None,
) -> dict[str, Any]:
    """Build a KubeRay ``ray.io/v1`` ``RayCluster`` custom resource manifest (pure)."""
    _ = ray_auth_token  # Token lives in a K8s Secret referenced via secretKeyRef (P0-13).
    merged_labels = {
        "app": "scale-forecasting",
        "managed-by": "scale-forecasting",
        "sf-job": plan.job_name,
        "sf-mode": "ray",
        **(labels or {}),
    }
    secret_name = auth_secret_name or f"{plan.job_name}-ray-auth"
    auth_env = (_ray_auth_secret_env_item(secret_name),)
    worker_replicas = max(0, plan.worker_count - 1)
    node_sel = _pod_node_selector(plan)
    head_spec: dict[str, Any] = {
        "tolerations": _pod_tolerations(plan),
        "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory"}}],
        "containers": [
            {
                "name": "ray-head",
                "image": plan.image_uri,
                "env": _pod_env_items(
                    plan,
                    settings=settings,
                    extra_env_items=auth_env,
                ),
                "resources": _pod_resource_requests(plan),
                "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}],
            }
        ],
    }
    worker_spec: dict[str, Any] = {
        "tolerations": _pod_tolerations(plan),
        "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory"}}],
        "containers": [
            {
                "name": "ray-worker",
                "image": plan.image_uri,
                "env": _pod_env_items(
                    plan,
                    settings=settings,
                    extra_env_items=auth_env,
                ),
                "resources": _pod_resource_requests(plan),
                "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}],
            }
        ],
    }
    if node_sel:
        head_spec["nodeSelector"] = node_sel
        worker_spec["nodeSelector"] = node_sel
    return {
        "apiVersion": "ray.io/v1",
        "kind": "RayCluster",
        "metadata": {
            "name": f"{plan.job_name}-ray",
            "namespace": plan.namespace,
            "labels": merged_labels,
        },
        "spec": {
            "rayVersion": "2.61.0",
            "headGroupSpec": {
                "rayStartParams": {
                    "port": "6379",
                    "dashboard-host": "0.0.0.0",
                    "disable-usage-stats": "true",
                },
                "template": {
                    "metadata": {"labels": {**merged_labels, "sf-ray-role": "head"}},
                    "spec": head_spec,
                },
            },
            "workerGroupSpecs": [
                {
                    "groupName": "default-group",
                    "replicas": worker_replicas,
                    "minReplicas": worker_replicas,
                    "maxReplicas": max(worker_replicas, plan.worker_count),
                    "rayStartParams": {"disable-usage-stats": "true"},
                    "template": {
                        "metadata": {"labels": {**merged_labels, "sf-ray-role": "worker"}},
                        "spec": worker_spec,
                    },
                }
            ],
        },
    }


def build_k8s_ray_manifests(
    plan: GkeJobPlan,
    driver_args: Sequence[str] = (),
    *,
    settings: Settings | None = None,
    labels: dict[str, str] | None = None,
    ray_auth_token: str | None = None,
) -> dict[str, Any]:
    """Build Kubernetes manifests for ``gke_mode="ray"`` (pure).

    Returns a dictionary containing:
    * ``job``: The Kubernetes ``batch/v1`` ``Job`` running ``RAY_GKE_BOOTSTRAP_CODE`` ->
      ``scale_forecasting.ray_entry``.
    * ``head_service``: Headless ``v1/Service`` exposing port ``6379`` when
      ``plan.worker_count > 1``, else ``None``.
    * ``worker_deployment``: ``apps/v1/Deployment`` of ``plan.worker_count - 1`` Ray worker pods
      joining ``<job_name>-head:6379`` when ``plan.worker_count > 1``, else ``None``.
    * ``kuberay_cluster``: The KubeRay ``ray.io/v1`` ``RayCluster`` specification.
    """
    token = ray_auth_token or secrets.token_hex(32)
    auth_secret = build_ray_auth_secret_manifest(plan, token=token, labels=labels)
    secret_name = str(auth_secret["metadata"]["name"])
    auth_env = (_ray_auth_secret_env_item(secret_name),)
    merged_labels = {
        "app": "scale-forecasting",
        "managed-by": "scale-forecasting",
        "sf-job": plan.job_name,
        "sf-mode": "ray",
        **(labels or {}),
    }
    head_svc_name = f"{plan.job_name}-head"
    worker_deploy_name = f"{plan.job_name}-workers"
    head_labels = {**merged_labels, "sf-ray-role": "head"}
    worker_labels = {**merged_labels, "sf-ray-role": "worker"}
    node_sel = _pod_node_selector(plan)

    container_args = ["--package-uri", plan.package_uri, *driver_args]
    driver_pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "tolerations": _pod_tolerations(plan),
        "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory"}}],
        "containers": [
            {
                "name": "ray-driver",
                "image": plan.image_uri,
                "command": ["/opt/venv/bin/python", "-c", RAY_GKE_BOOTSTRAP_CODE],
                "args": container_args,
                "env": _pod_env_items(
                    plan,
                    settings=settings,
                    extra_env={
                        "SF_RAY_EXPECTED_NODES": str(plan.worker_count),
                    },
                    extra_env_items=auth_env,
                ),
                "resources": _pod_resource_requests(plan),
                "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}],
            }
        ],
    }
    if node_sel:
        driver_pod_spec["nodeSelector"] = node_sel
    job_manifest = {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": plan.job_name,
            "namespace": plan.namespace,
            "labels": merged_labels,
        },
        "spec": {
            "completions": 1,
            "parallelism": 1,
            "backoffLimit": 0,
            "ttlSecondsAfterFinished": 3600,
            "template": {
                "metadata": {
                    "labels": head_labels,
                },
                "spec": driver_pod_spec,
            },
        },
    }

    head_service: dict[str, Any] | None = None
    worker_deployment: dict[str, Any] | None = None
    if plan.worker_count > 1:
        head_service = {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {
                "name": head_svc_name,
                "namespace": plan.namespace,
                "labels": merged_labels,
            },
            "spec": {
                "clusterIP": "None",
                "selector": {
                    "sf-job": plan.job_name,
                    "sf-ray-role": "head",
                },
                "ports": [
                    {"name": "gcs", "port": 6379, "targetPort": 6379},
                ],
            },
        }
        worker_pod_spec: dict[str, Any] = {
            "tolerations": _pod_tolerations(plan),
            "volumes": [{"name": "dshm", "emptyDir": {"medium": "Memory"}}],
            "containers": [
                {
                    "name": "ray-worker",
                    "image": plan.image_uri,
                    "command": [
                        "/opt/venv/bin/python",
                        "-c",
                        RAY_GKE_WORKER_BOOTSTRAP_CODE,
                    ],
                    "env": _pod_env_items(
                        plan,
                        settings=settings,
                        extra_env={
                            "SF_PACKAGE_URI": plan.package_uri,
                            "SF_RAY_HEAD_ADDRESS": f"{head_svc_name}:6379",
                        },
                        extra_env_items=auth_env,
                    ),
                    "resources": _pod_resource_requests(plan),
                    "volumeMounts": [{"name": "dshm", "mountPath": "/dev/shm"}],
                }
            ],
        }
        if node_sel:
            worker_pod_spec["nodeSelector"] = node_sel
        worker_deployment = {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {
                "name": worker_deploy_name,
                "namespace": plan.namespace,
                "labels": merged_labels,
            },
            "spec": {
                "replicas": plan.worker_count - 1,
                "selector": {
                    "matchLabels": {
                        "sf-job": plan.job_name,
                        "sf-ray-role": "worker",
                    }
                },
                "template": {
                    "metadata": {
                        "labels": worker_labels,
                    },
                    "spec": worker_pod_spec,
                },
            },
        }

    return {
        "auth_secret": auth_secret,
        "job": job_manifest,
        "head_service": head_service,
        "worker_deployment": worker_deployment,
        "kuberay_cluster": build_kuberay_cluster_manifest(
            plan,
            settings=settings,
            labels=labels,
            auth_secret_name=secret_name,
        ),
    }


def build_gke_cluster_spec(
    plan: GkeJobPlan,
    *,
    location: str,
    labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build the GKE ``projects.locations.clusters.create`` request body (pure)."""
    node_config: dict[str, Any] = {
        "machineType": plan.machine_type,
        "diskSizeGb": plan.boot_disk_gb,
        "diskType": "pd-balanced",
        "oauthScopes": ["https://www.googleapis.com/auth/cloud-platform"],
    }
    if plan.service_account:
        node_config["serviceAccount"] = plan.service_account
    if plan.accelerator_count > 0 and plan.accelerator_type:
        node_config["accelerators"] = [
            {
                "acceleratorType": plan.accelerator_type,
                "acceleratorCount": str(plan.accelerator_count),
                "gpuDriverInstallationConfig": {"gpuDriverVersion": "DEFAULT"},
            }
        ]

    cluster: dict[str, Any] = {
        "name": plan.cluster_name,
        "initialNodeCount": max(1, plan.worker_count),
        "nodeConfig": node_config,
        "autoscaling": {
            "enableNodeAutoprovisioning": False,
        },
        "ipAllocationPolicy": {"useIpAliases": True},
        "controlPlaneEndpointsConfig": {
            "dnsEndpointConfig": {"allowExternalTraffic": True},
        },
        "resourceLabels": {
            "managed-by": "scale-forecasting",
            **(labels or {}),
        },
    }
    if plan.subnetwork_uri:
        cluster["subnetwork"] = plan.subnetwork_uri
        cluster["privateClusterConfig"] = {"enablePrivateNodes": True}
        if "/networks/" in plan.subnetwork_uri:
            cluster["network"] = plan.subnetwork_uri.split("/subnetworks/")[0]
        elif "/subnetworks/" in plan.subnetwork_uri:
            subnet_name = plan.subnetwork_uri.rsplit("/subnetworks/", 1)[-1]
            if subnet_name.endswith("-compute"):
                cluster["network"] = subnet_name.removesuffix("-compute")
    return {"cluster": cluster}


pod_resource_requests = _pod_resource_requests
pod_env_items = _pod_env_items
pod_tolerations = _pod_tolerations
pod_node_selector = _pod_node_selector
