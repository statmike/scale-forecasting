"""Kubernetes REST API client for Jobs, Deployments, Services, Secrets, and Pods."""

from __future__ import annotations

import base64
import contextlib
import os
import sys
import tempfile
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from ..batch_infra import BatchInfra
from ..compute_fallback import US_ZONES, Candidate, resolve_candidates
from ..config import RunConfig
from ..errors import EngineError, get_logger
from ..settings import Settings

if TYPE_CHECKING:
    pass

from .cluster_api import authorized_session as _authorized_session
from .plan import HTTP_TIMEOUT_S as _HTTP_TIMEOUT_S

_log = get_logger(__name__)


class GkeK8sClient:
    """Direct REST client for a GKE cluster's Kubernetes API server using `AuthorizedSession`."""

    def __init__(self, cluster: dict[str, Any], *, session: Any | None = None) -> None:
        self.cluster_name = cluster.get("name", "")
        self.location = cluster.get("location", "")
        dns_cfg = (cluster.get("controlPlaneEndpointsConfig") or {}).get("dnsEndpointConfig") or {}
        dns_endpoint = dns_cfg.get("endpoint", "") if dns_cfg.get("allowExternalTraffic") else ""
        endpoint = dns_endpoint or cluster.get("endpoint", "")
        if not endpoint:
            raise EngineError(f"GKE cluster {self.cluster_name!r} has no control-plane endpoint")
        self.base_url = f"https://{endpoint}"
        facade = sys.modules.get("scale_forecasting.gke_submit")
        auth_fn = getattr(facade, "_authorized_session", _authorized_session)
        self.session = session or auth_fn()
        ca_b64 = (
            "" if dns_endpoint else cluster.get("masterAuth", {}).get("clusterCaCertificate", "")
        )
        self._ca_file: str | None = None
        if ca_b64:
            fd, path = tempfile.mkstemp(prefix="sf_gke_ca_", suffix=".pem")
            with os.fdopen(fd, "wb") as f:
                f.write(base64.b64decode(ca_b64))
            self._ca_file = path

    @property
    def verify(self) -> bool | str:
        return self._ca_file if self._ca_file else True

    def close(self) -> None:
        if self._ca_file and os.path.exists(self._ca_file):
            with contextlib.suppress(OSError):
                os.remove(self._ca_file)
            self._ca_file = None

    def __enter__(self) -> GkeK8sClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def create_job(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        name = manifest["metadata"]["name"]
        url = f"{self.base_url}/apis/batch/v1/namespaces/{quote(namespace)}/jobs"
        resp = self.session.post(url, json=manifest, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code == 409:
            existing = self.get_job(namespace, name)
            if existing is not None:
                return existing
        if resp.status_code >= 400:
            raise EngineError(
                f"Kubernetes Job create ({name!r}) failed (HTTP {resp.status_code}): "
                f"{resp.text[:500]}"
            )
        return dict(resp.json())

    def get_job(self, namespace: str, job_name: str) -> dict[str, Any] | None:
        url = f"{self.base_url}/apis/batch/v1/namespaces/{quote(namespace)}/jobs/{quote(job_name)}"
        resp = self.session.get(url, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise EngineError(
                f"Kubernetes Job get ({job_name!r}) failed (HTTP {resp.status_code}): "
                f"{resp.text[:500]}"
            )
        return dict(resp.json())

    def delete_job(self, namespace: str, job_name: str) -> None:
        url = (
            f"{self.base_url}/apis/batch/v1/namespaces/{quote(namespace)}"
            f"/jobs/{quote(job_name)}?propagationPolicy=Background"
        )
        resp = self.session.delete(url, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code not in (200, 202, 404) and resp.status_code >= 400:
            _log.warning(
                "Kubernetes Job delete (%s) returned HTTP %d: %s",
                job_name,
                resp.status_code,
                resp.text[:300],
            )

    def create_service(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        name = manifest["metadata"]["name"]
        url = f"{self.base_url}/api/v1/namespaces/{quote(namespace)}/services"
        resp = self.session.post(url, json=manifest, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code == 409:
            return manifest
        if resp.status_code >= 400:
            raise EngineError(
                f"Kubernetes Service create ({name!r}) failed (HTTP {resp.status_code}): "
                f"{resp.text[:500]}"
            )
        return dict(resp.json())

    def delete_service(self, namespace: str, name: str) -> None:
        url = (
            f"{self.base_url}/api/v1/namespaces/{quote(namespace, safe='')}"
            f"/services/{quote(name, safe='')}"
        )
        resp = self.session.delete(url, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code not in (200, 202, 404) and resp.status_code >= 400:
            _log.warning(
                "Kubernetes Service delete (%s) returned HTTP %d: %s",
                name,
                resp.status_code,
                resp.text[:300],
            )

    def create_secret(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        name = manifest["metadata"]["name"]
        url = f"{self.base_url}/api/v1/namespaces/{quote(namespace, safe='')}/secrets"
        resp = self.session.post(url, json=manifest, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code == 409:
            return manifest
        if resp.status_code >= 400:
            raise EngineError(
                f"Kubernetes Secret create ({name!r}) failed (HTTP {resp.status_code}): "
                f"{resp.text[:500]}"
            )
        return dict(resp.json())

    def delete_secret(self, namespace: str, name: str) -> None:
        url = (
            f"{self.base_url}/api/v1/namespaces/{quote(namespace, safe='')}"
            f"/secrets/{quote(name, safe='')}"
        )
        resp = self.session.delete(url, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code not in (200, 202, 404) and resp.status_code >= 400:
            _log.warning(
                "Kubernetes Secret delete (%s) returned HTTP %d: %s",
                name,
                resp.status_code,
                resp.text[:300],
            )

    def create_deployment(self, namespace: str, manifest: dict[str, Any]) -> dict[str, Any]:
        name = manifest["metadata"]["name"]
        url = f"{self.base_url}/apis/apps/v1/namespaces/{quote(namespace, safe='')}/deployments"
        resp = self.session.post(url, json=manifest, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code == 409:
            return manifest
        if resp.status_code >= 400:
            raise EngineError(
                f"Kubernetes Deployment create ({name!r}) failed (HTTP {resp.status_code}): "
                f"{resp.text[:500]}"
            )
        return dict(resp.json())

    def delete_deployment(self, namespace: str, name: str) -> None:
        url = (
            f"{self.base_url}/apis/apps/v1/namespaces/{quote(namespace, safe='')}"
            f"/deployments/{quote(name, safe='')}?propagationPolicy=Background"
        )
        resp = self.session.delete(url, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code not in (200, 202, 404) and resp.status_code >= 400:
            _log.warning(
                "Kubernetes Deployment delete (%s) returned HTTP %d: %s",
                name,
                resp.status_code,
                resp.text[:300],
            )

    def list_job_pods(self, namespace: str, job_name: str) -> list[dict[str, Any]]:
        url = (
            f"{self.base_url}/api/v1/namespaces/{quote(namespace)}"
            f"/pods?labelSelector=sf-job%3D{quote(job_name)}"
        )
        resp = self.session.get(url, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code != 200:
            return []
        return list(resp.json().get("items", []))

    def get_pod_logs(self, namespace: str, pod_name: str, *, tail_lines: int = 80) -> str:
        url = (
            f"{self.base_url}/api/v1/namespaces/{quote(namespace)}"
            f"/pods/{quote(pod_name)}/log?tailLines={tail_lines}"
        )
        resp = self.session.get(url, timeout=_HTTP_TIMEOUT_S, verify=self.verify)
        if resp.status_code != 200:
            return ""
        return str(resp.text)


def k8s_job_state(job_obj: dict[str, Any] | None) -> tuple[str, str]:
    """Classify a Kubernetes ``batch/v1`` ``Job`` status into ``(state, detail)`` (pure).

    Returns ``("SUCCEEDED" | "FAILED" | "RUNNING" | "NOT_FOUND", detail)``.
    """
    if job_obj is None:
        return "NOT_FOUND", "Kubernetes Job not found"
    spec = job_obj.get("spec") or {}
    status = job_obj.get("status") or {}
    completions = int(spec.get("completions") or 1)
    succeeded = int(status.get("succeeded") or 0)
    failed = int(status.get("failed") or 0)
    active = int(status.get("active") or 0)

    for cond in status.get("conditions") or []:
        ctype = cond.get("type")
        cstatus = cond.get("status")
        if ctype == "Complete" and cstatus == "True":
            return "SUCCEEDED", f"succeeded={succeeded}/{completions}"
        if ctype == "Failed" and cstatus == "True":
            reason = cond.get("reason") or "JobFailed"
            msg = cond.get("message") or ""
            return "FAILED", f"{reason}: {msg}".strip(": ")

    if succeeded >= completions:
        return "SUCCEEDED", f"succeeded={succeeded}/{completions}"
    if failed > 0 and active == 0:
        return "FAILED", f"failed={failed} active=0"
    return "RUNNING", f"active={active} succeeded={succeeded}/{completions}"


def resolve_gke_candidates(
    cfg: RunConfig,
    *,
    settings: Settings,
    infra: BatchInfra,
) -> list[Candidate]:
    """Explicit-zone candidates for ephemeral GKE cluster creation (pure)."""
    if cfg.compute.ray_regions:
        out: list[Candidate] = []
        for reg in cfg.compute.ray_regions:
            # "" is the plan's "default network" value (`GkeJobPlan.subnetwork_uri`) for a
            # cross-region candidate, whose subnet the deployment's cannot serve.
            sub = infra.subnetwork_uri if reg == settings.region else ""
            zones = US_ZONES.get(reg, (f"{reg}-a",))
            for z in zones:
                out.append(Candidate(region=reg, zone=z, subnetwork_uri=sub))
        return out
    raw = resolve_candidates(settings=settings, infra=infra)
    explicit = [c for c in raw if c.zone is not None]
    if explicit:
        return explicit
    zones = US_ZONES.get(settings.region, (f"{settings.region}-a",))
    return [
        Candidate(region=settings.region, zone=z, subnetwork_uri=infra.subnetwork_uri)
        for z in zones
    ]
