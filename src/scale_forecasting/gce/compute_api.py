"""GCE Compute REST API client, operation wait, and GCS status marker polling."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Any

from ..batch_infra import BatchInfra
from ..compute_fallback import US_ZONES, Candidate, resolve_candidates
from ..errors import EngineError, get_logger
from ..job_wait import is_stalled
from ..settings import Settings
from .plan import status_object_path

if TYPE_CHECKING:
    pass

from .plan import (
    COMPUTE_API as _COMPUTE_API,
)
from .plan import (
    HTTP_TIMEOUT_S as _HTTP_TIMEOUT_S,
)
from .plan import (
    POLL_INTERVAL_SECONDS as _POLL_INTERVAL_SECONDS,
)
from .plan import (
    TERMINATED_INSTANCE_STATES as _TERMINATED_INSTANCE_STATES,
)
from .plan import (
    WATCHDOG_CHECK_SECONDS as _WATCHDOG_CHECK_SECONDS,
)
from .plan import (
    GceInstancePlan,
)

_log = get_logger(__name__)


def _authorized_session() -> Any:  # pragma: no cover - live GCP I/O
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return AuthorizedSession(creds)


def _instance_url(project_id: str, zone: str, instance_name: str) -> str:
    return f"{_COMPUTE_API}/projects/{project_id}/zones/{zone}/instances/{instance_name}"


def _write_status_marker(
    bucket_name: str,
    object_name: str,
    payload: dict[str, Any],
) -> None:  # pragma: no cover - live GCS I/O
    if not bucket_name or not object_name:
        return
    from google.cloud import storage

    blob = storage.Client().bucket(bucket_name).blob(object_name)
    blob.upload_from_string(json.dumps(payload), content_type="application/json")


def read_status_marker(
    bucket_name: str,
    object_or_instance_name: str,
    *,
    project_id: str | None = None,
) -> dict[str, Any] | None:  # pragma: no cover - live GCS I/O
    """Read the GCS status marker written by `submit_gce` / the guest startup script, or `None`."""
    if not bucket_name or not object_or_instance_name:
        return None
    from google.api_core.exceptions import NotFound
    from google.cloud import storage

    object_name = (
        object_or_instance_name
        if object_or_instance_name.startswith("runs/")
        else status_object_path(object_or_instance_name)
    )
    client = storage.Client(project=project_id) if project_id else storage.Client()
    blob = client.bucket(bucket_name).blob(object_name)
    try:
        raw = blob.download_as_text()
    except NotFound:
        return None
    except Exception as exc:  # noqa: BLE001
        _log.debug("could not read GCE status marker gs://%s/%s: %r", bucket_name, object_name, exc)
        return None
    try:
        doc = json.loads(raw)
        return doc if isinstance(doc, dict) else None
    except ValueError:
        return None


def get_instance(
    project_id: str,
    zone: str,
    instance_name: str,
    *,
    session: Any = None,
    timeout: float = _HTTP_TIMEOUT_S,
) -> dict[str, Any] | None:  # pragma: no cover - live GCE I/O
    """Return the Compute Engine instance resource dict, or ``None`` on 404."""
    sess = session or _authorized_session()
    resp = sess.get(_instance_url(project_id, zone, instance_name), timeout=timeout)
    if resp.status_code == 404:
        return None
    if resp.status_code >= 400:
        raise EngineError(
            f"GCE instances.get({instance_name} in {zone}) failed ({resp.status_code}): {resp.text}"
        )
    data = resp.json()
    return data if isinstance(data, dict) else None


def delete_instance(
    project_id: str,
    zone: str,
    instance_name: str,
    *,
    session: Any = None,
    timeout: float = _HTTP_TIMEOUT_S,
) -> bool:  # pragma: no cover - live GCE I/O
    """Best-effort delete of a GCE instance; returns True if a delete was accepted, False on 404."""
    try:
        sess = session or _authorized_session()
        resp = sess.delete(_instance_url(project_id, zone, instance_name), timeout=timeout)
        if resp.status_code == 404:
            return False
        if resp.status_code >= 400:
            _log.warning(
                "GCE instances.delete(%s in %s) returned %d: %s",
                instance_name,
                zone,
                resp.status_code,
                resp.text[:300],
            )
            return False
        return True
    except Exception as exc:  # noqa: BLE001 - best-effort teardown
        _log.warning("GCE instances.delete(%s in %s) failed: %r", instance_name, zone, exc)
        return False


def _insert_and_wait_running(
    session: Any,
    project_id: str,
    zone: str,
    spec_dict: dict[str, Any],
    *,
    poll_interval_s: float = 5.0,
    provision_timeout_s: float = 300.0,
) -> dict[str, Any]:  # pragma: no cover - live GCE I/O
    """Insert a GCE instance and wait until its zonal operation completes and VM reaches RUNNING."""
    url = f"{_COMPUTE_API}/projects/{project_id}/zones/{zone}/instances"
    resp = session.post(url, json=spec_dict, timeout=_HTTP_TIMEOUT_S)
    if resp.status_code >= 400:
        raise EngineError(
            f"GCE instances.insert({spec_dict.get('name')} in {zone}) failed "
            f"({resp.status_code}): {resp.text}"
        )
    op = resp.json()
    op_name = op.get("name")
    instance_name = str(spec_dict["name"])
    deadline = time.monotonic() + provision_timeout_s

    while op_name and time.monotonic() < deadline:
        op_url = f"{_COMPUTE_API}/projects/{project_id}/zones/{zone}/operations/{op_name}"
        op_resp = session.get(op_url, timeout=_HTTP_TIMEOUT_S)
        if op_resp.status_code < 400:
            op_doc = op_resp.json()
            if op_doc.get("error"):
                errors = op_doc["error"].get("errors") or [op_doc["error"]]
                msg = "; ".join(f"{e.get('code', 'ERROR')}: {e.get('message', '')}" for e in errors)
                delete_instance(project_id, zone, instance_name, session=session)
                raise EngineError(
                    f"GCE instances.insert({instance_name} in {zone}) operation failed: {msg}"
                )
            if op_doc.get("status") == "DONE":
                break
        time.sleep(poll_interval_s)

    while time.monotonic() < deadline:
        inst = get_instance(project_id, zone, instance_name, session=session)
        if inst is None:
            # Fast run that already self-deleted after writing its status marker
            return {"name": instance_name, "status": "TERMINATED"}
        st = str(inst.get("status", ""))
        if st == "RUNNING" or st in _TERMINATED_INSTANCE_STATES:
            return inst
        time.sleep(poll_interval_s)

    delete_instance(project_id, zone, instance_name, session=session)
    raise EngineError(
        f"GCE instance {instance_name} in {zone} did not reach RUNNING within "
        f"{provision_timeout_s:.0f}s"
    )


def resolve_gce_candidates(
    *,
    settings: Settings,
    infra: BatchInfra,
) -> list[Candidate]:
    """Explicit-zone candidates for GCE VM creation (pure).

    Compute Engine `instances.insert` is zonal, so auto-zone (`zone=None`) entries from
    `resolve_candidates` are expanded to explicit zones (`US_ZONES` fallback when needed).
    """
    raw = resolve_candidates(settings=settings, infra=infra)
    explicit = [c for c in raw if c.zone is not None]
    if explicit:
        return explicit
    zones = US_ZONES.get(settings.region, (f"{settings.region}-a",))
    return [
        Candidate(region=settings.region, zone=z, subnetwork_uri=infra.subnetwork_uri)
        for z in zones
    ]


def _poll_gce_instance(
    session: Any,
    project_id: str,
    zone: str,
    plan: GceInstancePlan,
    *,
    run_id: str,
    wait_timeout: float,
    grace_s: int,
    since: Any,
    poll_interval_s: float = _POLL_INTERVAL_SECONDS,
) -> dict[str, Any]:  # pragma: no cover - live GCE I/O
    """Poll the GCS status marker + GCE VM state until completion, enforcing the stall watchdog."""
    from ..job_outcome import cells_written

    started = time.monotonic()
    deadline = started + wait_timeout
    last_watchdog = started
    watching = grace_s > 0
    saw_terminated_at: float | None = None

    while True:
        marker = read_status_marker(plan.status_bucket, plan.status_object)
        if marker is not None and marker.get("status") in {"SUCCEEDED", "FAILED"}:
            return marker

        inst = get_instance(project_id, zone, plan.instance_name, session=session)
        inst_state = str(inst.get("status", "")) if inst is not None else "NOT_FOUND"

        if inst is None or inst_state in _TERMINATED_INSTANCE_STATES:
            # Give the guest cleanup trap a brief grace window to finish uploading the marker
            if saw_terminated_at is None:
                saw_terminated_at = time.monotonic()
            elif (time.monotonic() - saw_terminated_at) >= 15.0:
                final_marker = read_status_marker(plan.status_bucket, plan.status_object)
                if final_marker is not None and final_marker.get("status") in {
                    "SUCCEEDED",
                    "FAILED",
                }:
                    return final_marker
                return {
                    "status": "FAILED",
                    "exit_code": -1,
                    "instance": plan.instance_name,
                    "zone": zone,
                    "detail": (
                        f"GCE instance {plan.instance_name} reached {inst_state} before writing "
                        f"a terminal status marker"
                    ),
                }

        now = time.monotonic()
        if now >= deadline:
            delete_instance(project_id, zone, plan.instance_name, session=session)
            raise EngineError(
                f"GCE instance {plan.instance_name} in {zone} did not finish within "
                f"{wait_timeout:.0f}s (last VM state: {inst_state})"
            )

        if (
            watching
            and (now - started) >= grace_s
            and (now - last_watchdog) >= _WATCHDOG_CHECK_SECONDS
        ):
            last_watchdog = now
            elapsed = now - started
            cells = cells_written(run_id, since=since)
            if cells:
                _log.info(
                    "GCE instance %s has written %d cell(s); watchdog stands down",
                    plan.instance_name,
                    cells,
                )
                watching = False
            elif is_stalled(elapsed_s=elapsed, grace_s=grace_s, cells=cells):
                _log.error(
                    "GCE instance %s wrote no cells in %.0f min; deleting VM",
                    plan.instance_name,
                    elapsed / 60,
                )
                delete_instance(project_id, zone, plan.instance_name, session=session)
                raise EngineError(
                    f"GCE instance {plan.instance_name} wrote no forecast rows in "
                    f"{elapsed / 60:.0f} minutes and was deleted (stall watchdog)"
                )

        time.sleep(poll_interval_s)


authorized_session = _authorized_session
instance_url = _instance_url
write_status_marker = _write_status_marker
insert_and_wait_running = _insert_and_wait_running
poll_gce_instance = _poll_gce_instance
