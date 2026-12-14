"""GKE Container API cluster CRUD and LRO wait helpers."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from ..errors import EngineError, get_logger

if TYPE_CHECKING:
    pass

from .manifests import build_gke_cluster_spec
from .plan import (
    GKE_API as _GKE_API,
)
from .plan import (
    GKE_OP_TIMEOUT_S as _GKE_OP_TIMEOUT_S,
)
from .plan import (
    HTTP_TIMEOUT_S as _HTTP_TIMEOUT_S,
)
from .plan import (
    GkeJobPlan,
)

_log = get_logger(__name__)


def _authorized_session() -> Any:  # pragma: no cover - live GCP auth
    """Build an ADC-authenticated `AuthorizedSession` for GKE and K8s REST API calls."""
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    return AuthorizedSession(creds)


def get_gke_cluster(
    project_id: str,
    location: str,
    cluster_name: str,
    *,
    session: Any | None = None,
) -> dict[str, Any] | None:  # pragma: no cover - live GKE I/O
    """Fetch a GKE cluster resource by ``(project_id, location, cluster_name)`` (`None` on 404).

    When ``location`` is a region (e.g. ``us-central1``) and the direct regional lookup returns 404,
    also searches clusters across ``locations/-`` in the project so a standing zonal cluster in that
    region (e.g. ``us-central1-a``) is resolved automatically.
    """
    sess = session or _authorized_session()
    url = (
        f"{_GKE_API}/projects/{quote(project_id, safe='')}/locations/{quote(location, safe='')}"
        f"/clusters/{quote(cluster_name, safe='')}"
    )
    resp = sess.get(url, timeout=_HTTP_TIMEOUT_S)
    if resp.status_code == 200:
        return dict(resp.json())
    if resp.status_code != 404:
        raise EngineError(
            f"GKE clusters.get({cluster_name!r}, location={location!r}) failed "
            f"(HTTP {resp.status_code}): {resp.text[:500]}"
        )
    # Fallback search across project locations when location was a region name — strictly filtered
    # to the requested region or its zones so we never attach to a cluster in another region.
    all_url = f"{_GKE_API}/projects/{quote(project_id, safe='')}/locations/-/clusters"
    all_resp = sess.get(all_url, timeout=_HTTP_TIMEOUT_S)
    if all_resp.status_code == 200:
        region_prefix = f"{location}-"
        for c in all_resp.json().get("clusters", []):
            c_loc = str(c.get("location") or "")
            if c.get("name") == cluster_name and (
                c_loc == location or c_loc.startswith(region_prefix)
            ):
                return dict(c)
    return None


def _wait_gke_operation(
    project_id: str,
    location: str,
    op_name: str,
    *,
    session: Any | None = None,
    timeout_s: float = _GKE_OP_TIMEOUT_S,
) -> None:  # pragma: no cover - live GKE I/O
    """Block until a GKE Control Plane operation reaches ``DONE``."""
    sess = session or _authorized_session()
    op_id = op_name.rsplit("/", 1)[-1]
    url = (
        f"{_GKE_API}/projects/{quote(project_id, safe='')}/locations/{quote(location, safe='')}"
        f"/operations/{quote(op_id, safe='')}"
    )
    deadline = time.monotonic() + timeout_s
    transient_errors = 0
    while time.monotonic() < deadline:
        resp = sess.get(url, timeout=_HTTP_TIMEOUT_S)
        if resp.status_code == 404:
            raise EngineError(
                f"GKE operation {op_id} in {location} was not found (HTTP 404): {resp.text[:500]}"
            )
        if resp.status_code in (429, 500, 502, 503, 504) and transient_errors < 5:
            transient_errors += 1
            _log.warning(
                "GKE operations.get(%s) returned transient HTTP %d (%d/5); retrying.",
                op_id,
                resp.status_code,
                transient_errors,
            )
            time.sleep(min(5.0 * transient_errors, 15.0))
            continue
        if resp.status_code >= 400:
            raise EngineError(
                f"GKE operations.get({op_id}) failed (HTTP {resp.status_code}): {resp.text[:500]}"
            )
        transient_errors = 0
        body = resp.json()
        if body.get("status") == "DONE":
            err = body.get("error") or body.get("statusMessage")
            if err:
                raise EngineError(f"GKE operation {op_id} in {location} failed: {err}")
            return
        time.sleep(5.0)
    raise EngineError(f"GKE operation {op_id} in {location} timed out after {timeout_s:.0f}s")


def create_gke_cluster(
    project_id: str,
    location: str,
    plan: GkeJobPlan,
    *,
    labels: dict[str, str] | None = None,
    session: Any | None = None,
) -> dict[str, Any]:  # pragma: no cover - live GKE I/O
    """Create a GKE cluster and wait until its status is ``RUNNING``."""
    sess = session or _authorized_session()
    existing = get_gke_cluster(project_id, location, plan.cluster_name, session=sess)
    if existing is not None:
        status = existing.get("status", "")
        if status == "RUNNING":
            return existing
        if status == "PROVISIONING":
            deadline = time.monotonic() + _GKE_OP_TIMEOUT_S
            while time.monotonic() < deadline:
                cur = get_gke_cluster(project_id, location, plan.cluster_name, session=sess)
                if cur is not None and cur.get("status") == "RUNNING":
                    return cur
                time.sleep(10.0)
            raise EngineError(
                f"Existing GKE cluster {plan.cluster_name!r} in {location} remained PROVISIONING "
                f"after {_GKE_OP_TIMEOUT_S:.0f}s."
            )
    url = (
        f"{_GKE_API}/projects/{quote(project_id, safe='')}"
        f"/locations/{quote(location, safe='')}/clusters"
    )
    body = build_gke_cluster_spec(plan, location=location, labels=labels)
    if (
        plan.subnetwork_uri
        and "network" not in body["cluster"]
        and plan.subnetwork_uri.startswith("https://")
    ):
        try:
            sub_resp = sess.get(plan.subnetwork_uri, timeout=_HTTP_TIMEOUT_S)
            if sub_resp.status_code == 200 and sub_resp.json().get("network"):
                body["cluster"]["network"] = sub_resp.json()["network"]
        except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
            _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
    resp = sess.post(url, json=body, timeout=_HTTP_TIMEOUT_S)
    if resp.status_code >= 400:
        raise EngineError(
            f"GKE clusters.create({plan.cluster_name!r}, location={location!r}) failed "
            f"(HTTP {resp.status_code}): {resp.text[:500]}"
        )
    op = resp.json()
    try:
        _wait_gke_operation(project_id, location, op.get("name", ""), session=sess)
        cluster = get_gke_cluster(project_id, location, plan.cluster_name, session=sess)
        if cluster is None or cluster.get("status") != "RUNNING":
            raise EngineError(
                f"GKE cluster {plan.cluster_name!r} in {location} did not reach RUNNING "
                "after create"
            )
        return cluster
    except Exception:
        _log.warning(
            "Rolling back partially created GKE cluster %s in %s after create-wait failure",
            plan.cluster_name,
            location,
        )
        try:
            delete_gke_cluster(
                project_id,
                location,
                plan.cluster_name,
                wait=False,
                session=sess,
            )
        except Exception as rollback_exc:  # noqa: BLE001 - preserve original create failure
            _log.warning(
                "Rollback delete for GKE cluster %s in %s failed: %r",
                plan.cluster_name,
                location,
                rollback_exc,
            )
        raise


def delete_gke_cluster(
    project_id: str,
    location: str,
    cluster_name: str,
    *,
    wait: bool = True,
    session: Any | None = None,
) -> None:  # pragma: no cover - live GKE I/O
    """Delete a GKE cluster (idempotent on 404). Blocks until deleted when ``wait=True``."""
    sess = session or _authorized_session()
    cluster = get_gke_cluster(project_id, location, cluster_name, session=sess)
    if cluster is None:
        return
    actual_loc = cluster.get("location") or location
    url = (
        f"{_GKE_API}/projects/{quote(project_id)}/locations/{quote(actual_loc)}"
        f"/clusters/{quote(cluster_name)}"
    )
    resp = sess.delete(url, timeout=_HTTP_TIMEOUT_S)
    if resp.status_code == 404:
        return
    if resp.status_code >= 400:
        _log.warning(
            "GKE clusters.delete(%s, location=%s) returned HTTP %d: %s",
            cluster_name,
            actual_loc,
            resp.status_code,
            resp.text[:300],
        )
        return
    if wait:
        op = resp.json()
        if op.get("name"):
            _wait_gke_operation(project_id, actual_loc, op["name"], session=sess)


authorized_session = _authorized_session
wait_gke_operation = _wait_gke_operation
