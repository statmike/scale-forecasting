"""GCE single-VM and GKE Job runtime probes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..batch_telemetry import platform_phases
from ..errors import get_logger
from .vocabulary import (
    NATIVE_FAILED,
    NATIVE_NOT_FOUND,
    NATIVE_RUNNING,
    NATIVE_SUCCEEDED,
    NATIVE_UNKNOWN,
    CancelResult,
    ProbeHandle,
    ProbeResult,
)

if TYPE_CHECKING:
    from ..settings import Settings

from .spark_ray_probes import (
    PROBE_TIMEOUT_S as _PROBE_TIMEOUT_S,
)
from .spark_ray_probes import (
    cancel_failure as _cancel_failure,
)
from .spark_ray_probes import (
    short_detail as _short_detail,
)

_log = get_logger(__name__)

_GCE_RUNNING_STATES = frozenset({"PROVISIONING", "STAGING", "RUNNING", "REPAIRING"})
_GCE_TERMINAL_STATES = frozenset({"STOPPING", "STOPPED", "SUSPENDING", "SUSPENDED", "TERMINATED"})


class GceProbe:
    """Probe a Compute Engine single-VM job via its GCS status marker and GCE instance state.

    Because GCE VMs self-delete on container exit (`trap cleanup EXIT`), a completed GCE job's
    authoritative terminal state lives in its GCS status marker
    (`gs://<code_bucket>/runs/gce-status/<instance_name>.json`), while a running or provisioning VM
    is visible via ``instances.get``.
    """

    name = "gce"

    @staticmethod
    def _resolve_zone_and_name(handle: ProbeHandle, settings: Settings) -> tuple[str, str]:
        resource = handle.resource_name or ""
        if "/zones/" in resource and "/instances/" in resource:
            parts = resource.split("/")
            zone_idx = parts.index("zones") + 1
            inst_idx = parts.index("instances") + 1
            if zone_idx < len(parts) and inst_idx < len(parts):
                return parts[zone_idx], parts[inst_idx]
        region_or_zone = handle.region or settings.region
        zone = region_or_zone if region_or_zone.count("-") >= 2 else f"{region_or_zone}-a"
        return zone, handle.native_id

    @staticmethod
    def _resolve_status_bucket(settings: Settings) -> str:
        try:
            from ..batch_infra import BatchInfra

            return BatchInfra.resolve().code_bucket
        except Exception as _exc:  # noqa: BLE001
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            w = getattr(settings, "warehouse_uri", "") or ""
            if w.startswith("gs://"):
                return w.removeprefix("gs://").split("/", 1)[0]
            return ""

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        if not handle.native_id:
            return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="gce instance id not set")
        try:
            from ..gce_submit import get_instance, read_status_marker

            status_bucket = self._resolve_status_bucket(settings)
            marker = (
                read_status_marker(status_bucket, handle.native_id, project_id=settings.project_id)
                if status_bucket
                else None
            )
            if marker is not None:
                if "provision_s" not in marker and any(
                    k in marker for k in ("boot_epoch", "exec_start_epoch", "end_epoch")
                ):
                    phases = platform_phases(
                        marker.get("create_epoch") or handle.created_at or marker.get("boot_epoch"),
                        marker.get("exec_start_epoch") or marker.get("boot_epoch"),
                        marker.get("end_epoch"),
                    )
                    marker = {**marker, **phases}
                m_state = str(marker.get("status") or marker.get("state") or "").upper()
                exit_code = marker.get("exit_code")
                if m_state == "SUCCEEDED":
                    return ProbeResult(
                        NATIVE_SUCCEEDED,
                        exists=True,
                        detail="gce container exited 0",
                        telemetry=marker,
                    )
                if m_state == "FAILED":
                    return ProbeResult(
                        NATIVE_FAILED,
                        exists=True,
                        detail=f"gce container exited {exit_code}",
                        telemetry=marker,
                    )

            zone, instance_name = self._resolve_zone_and_name(handle, settings)
            inst = get_instance(settings.project_id, zone, instance_name, timeout=_PROBE_TIMEOUT_S)
            if inst is None:
                if marker is not None:
                    # Marker said RUNNING/BOOTING, but the VM is now gone without writing SUCCEEDED
                    # (e.g. preempted, OOM-killed, or TTL-deleted).
                    return ProbeResult(
                        NATIVE_FAILED,
                        exists=True,
                        detail="gce instance terminated before writing terminal marker",
                        telemetry=marker,
                    )
                return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="gce instance not found")

            status = str(inst.get("status") or "").upper()
            if status in _GCE_RUNNING_STATES:
                return ProbeResult(NATIVE_RUNNING, exists=True, detail=f"gce status={status}")
            if status in _GCE_TERMINAL_STATES:
                return ProbeResult(
                    NATIVE_FAILED,
                    exists=True,
                    detail=f"gce instance {status.lower()} without success marker",
                )
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=f"gce status={status}")
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        if not handle.native_id:
            return CancelResult(stopped=False, already_gone=False, detail="gce instance id not set")
        try:
            from ..gce_submit import delete_instance

            zone, instance_name = self._resolve_zone_and_name(handle, settings)
            deleted = delete_instance(
                settings.project_id, zone, instance_name, timeout=_PROBE_TIMEOUT_S
            )
            if not deleted:
                return CancelResult(
                    stopped=False, already_gone=True, detail="gce instance already gone"
                )
            return CancelResult(
                stopped=True, already_gone=False, detail="gce instance deletion issued"
            )
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)


class GkeProbe:
    """Probe a Google Kubernetes Engine Job via the GKE cluster & K8s ``batch/v1`` Job API."""

    name = "gke"

    @staticmethod
    def _resolve_coordinates(handle: ProbeHandle, settings: Settings) -> tuple[str, str, str, str]:
        """Return ``(location, cluster_name, namespace, job_name)`` from ``handle`` (pure)."""
        from ..gke.plan import ephemeral_cluster_name as _ephemeral_cluster_name

        resource = handle.resource_name or ""
        parts = resource.split("/") if resource else []
        if "locations" in parts and "clusters" in parts:
            loc_idx = parts.index("locations") + 1
            cl_idx = parts.index("clusters") + 1
            ns_idx = parts.index("namespaces") + 1 if "namespaces" in parts else -1
            job_idx = parts.index("jobs") + 1 if "jobs" in parts else -1
            loc = parts[loc_idx] if loc_idx < len(parts) else (handle.region or settings.region)
            cl = parts[cl_idx] if cl_idx < len(parts) else _ephemeral_cluster_name(handle.native_id)
            ns = parts[ns_idx] if 0 < ns_idx < len(parts) else "default"
            jb = parts[job_idx] if 0 < job_idx < len(parts) else handle.native_id
            return loc, cl, ns, jb

        location = handle.region or settings.region
        cluster_name = ""
        try:
            from ..batch_infra import BatchInfra

            cluster_name = BatchInfra.resolve().gke_cluster_name or ""
        except Exception as _exc:  # noqa: BLE001
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            cluster_name = ""
        if not cluster_name:
            cluster_name = _ephemeral_cluster_name(handle.native_id)
        return location, cluster_name, "default", handle.native_id

    def check(self, handle: ProbeHandle, *, settings: Settings) -> ProbeResult:
        if not handle.native_id:
            return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="gke job id not set")
        try:
            from ..gke_submit import GkeK8sClient, get_gke_cluster, k8s_job_state

            location, cluster_name, namespace, job_name = self._resolve_coordinates(
                handle, settings
            )
            cluster = get_gke_cluster(settings.project_id, location, cluster_name)
            if cluster is None:
                return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail="gke cluster not found")
            c_status = str(cluster.get("status") or "").upper()
            if c_status == "PROVISIONING":
                return ProbeResult(NATIVE_RUNNING, exists=True, detail="gke cluster provisioning")
            if c_status in {"STOPPING", "ERROR", "DEGRADED"} and not cluster.get("endpoint"):
                return ProbeResult(
                    NATIVE_FAILED, exists=True, detail=f"gke cluster status={c_status}"
                )

            with GkeK8sClient(cluster) as k8s:
                job_obj = k8s.get_job(namespace, job_name)
            state, detail = k8s_job_state(job_obj)
            if state == "NOT_FOUND":
                return ProbeResult(NATIVE_NOT_FOUND, exists=False, detail=detail)
            meta = (job_obj or {}).get("metadata") or {}
            st = (job_obj or {}).get("status") or {}
            create_ts = (
                cluster.get("createTime") or meta.get("creationTimestamp") or handle.created_at
            )
            start_ts = st.get("startTime") or meta.get("creationTimestamp")
            end_ts = st.get("completionTime")
            telem: dict[str, Any] = {}
            if any(x is not None for x in (create_ts, start_ts, end_ts)):
                phases = platform_phases(create_ts, start_ts, end_ts)
                if any(v is not None for v in phases.values()):
                    telem = phases
            if state == "SUCCEEDED":
                return ProbeResult(NATIVE_SUCCEEDED, exists=True, detail=detail, telemetry=telem)
            if state == "FAILED":
                return ProbeResult(NATIVE_FAILED, exists=True, detail=detail, telemetry=telem)
            return ProbeResult(NATIVE_RUNNING, exists=True, detail=detail, telemetry=telem)
        except Exception as exc:  # noqa: BLE001 - a probe is advisory: degrade, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return ProbeResult(NATIVE_UNKNOWN, exists=True, detail=_short_detail(exc))

    def cancel(self, handle: ProbeHandle, *, settings: Settings) -> CancelResult:
        if not handle.native_id:
            return CancelResult(stopped=False, already_gone=False, detail="gke job id not set")
        try:
            from ..gke_submit import GkeK8sClient, get_gke_cluster

            location, cluster_name, namespace, job_name = self._resolve_coordinates(
                handle, settings
            )
            cluster = get_gke_cluster(settings.project_id, location, cluster_name)
            if cluster is None:
                return CancelResult(
                    stopped=False, already_gone=True, detail="gke cluster already gone"
                )
            with GkeK8sClient(cluster) as k8s:
                existing = k8s.get_job(namespace, job_name)
                if existing is None:
                    return CancelResult(
                        stopped=False, already_gone=True, detail="gke job already gone"
                    )
                k8s.delete_job(namespace, job_name)
            return CancelResult(stopped=True, already_gone=False, detail="gke job deletion issued")
        except Exception as exc:  # noqa: BLE001 - cancel is advisory: report failure, never raise
            _log.debug("Runtime probe advisory catch: %s", exc, exc_info=True)
            return _cancel_failure(exc)


GCE_RUNNING_STATES = _GCE_RUNNING_STATES
GCE_TERMINAL_STATES = _GCE_TERMINAL_STATES
