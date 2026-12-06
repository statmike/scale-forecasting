"""Authenticated Google Cloud REST transport for Knowledge Catalog & Conversational Analytics API.

Uses ``google.auth.transport.requests.AuthorizedSession`` (already included in the ``[gcp]`` extra
via ``google-auth`` and ``requests``) so ``scale_forecasting.bq_agent`` talks directly to the GA
``v1`` endpoints of ``geminidataanalytics.googleapis.com`` and ``dataplex.googleapis.com`` without
forcing extra generated gRPC client distributions onto workers or notebooks.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

from ..errors import RegistryError, require_modules

logger = logging.getLogger(__name__)

GEMINI_ANALYTICS_BASE_URL = "https://geminidataanalytics.googleapis.com/v1"
KNOWLEDGE_CATALOG_BASE_URL = "https://dataplex.googleapis.com/v1"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

_DEFAULT_TIMEOUT_SECONDS = 120.0
_LRO_POLL_INTERVAL_SECONDS = 1.5
_LRO_MAX_WAIT_SECONDS = 90.0
_PROJECT_NUMBER_CACHE: dict[str, str] = {}
_SYNTHETIC_PROJECT_PREFIXES = ("your-", "test-", "test_", "demo-", "fake-", "example")


def build_authorized_session(project_id: str) -> Any:  # pragma: no cover - GCP auth boundary
    """Build an ADC ``AuthorizedSession`` billing API quota against ``project_id``."""
    require_modules(
        ("google.auth", "google.auth.transport.requests", "requests"),
        extra="gcp",
        purpose="Calling BigQuery Conversational Analytics & Knowledge Catalog APIs",
    )
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    credentials, _ = google.auth.default(scopes=[CLOUD_PLATFORM_SCOPE])
    session: Any = AuthorizedSession(credentials)
    session.headers.update(
        {
            "Content-Type": "application/json",
            "x-goog-user-project": project_id,
        }
    )
    session._sf_managed_session = True
    return session


def close_session(session: Any) -> None:
    """Close an HTTP session if it exposes a callable ``close()`` method."""
    close_fn = getattr(session, "close", None)
    if callable(close_fn):
        close_fn()


def request_exception_types() -> tuple[type[BaseException], ...]:
    """Return ``(requests.RequestException,)`` when `requests` is installed, else ``()``."""
    try:
        import requests

        return (requests.RequestException,)
    except ImportError:
        return ()


def service_disabled_hint(status_code: int, detail: str) -> str:
    """Return an API-enablement hint when Google Cloud responds with HTTP 403 SERVICE_DISABLED."""
    if status_code == 403 and ("SERVICE_DISABLED" in detail or "has not been used" in detail):
        return (
            " Ensure geminidataanalytics.googleapis.com, cloudaicompanion.googleapis.com, "
            "and dataplex.googleapis.com are enabled on the target project (or apply the "
            "updated terraform/main module with enable_bq_agent = true)."
        )
    return ""


def request_json(
    session: Any,
    method: str,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
    allow_not_found: bool = False,
    timeout: float = _DEFAULT_TIMEOUT_SECONDS,
    service_label: str = "Google Cloud API",
) -> Any:
    """Execute an authenticated JSON HTTP request and raise `RegistryError` on error."""
    try:
        response = session.request(
            method=method,
            url=url,
            params=params,
            json=json_body,
            timeout=timeout,
        )
    except request_exception_types() as exc:
        raise RegistryError(
            f"{service_label} {method} {url} network/transport error: {exc}"
        ) from exc
    if allow_not_found and response.status_code == 404:
        return None
    if response.status_code >= 400:
        detail = response.text.strip()
        hint = service_disabled_hint(response.status_code, detail)
        raise RegistryError(
            f"{service_label} {method} {url} failed (HTTP {response.status_code}): {detail}{hint}"
        )
    if not response.text.strip():
        return {}
    try:
        return response.json()
    except ValueError as exc:
        preview = response.text.strip()[:240]
        raise RegistryError(
            f"{service_label} {method} {url} returned invalid JSON: {exc} (body={preview!r})"
        ) from exc


def wait_for_lro(
    session: Any,
    operation: dict[str, Any],
    *,
    base_url: str,
    service_label: str,
    max_wait_seconds: float = _LRO_MAX_WAIT_SECONDS,
) -> dict[str, Any]:
    """Poll a Google Cloud Long-Running Operation (LRO) until ``done=True``."""
    raw_name = str(operation.get("name", ""))
    if operation.get("done") or "/operations/" not in raw_name:
        if operation.get("error"):
            raise RegistryError(f"{service_label} operation failed: {operation['error']}")
        return dict(operation.get("response", operation))

    op_name = str(operation["name"]).lstrip("/")
    op_url = f"{base_url}/{op_name}"
    deadline = time.monotonic() + max_wait_seconds
    current = operation
    while not current.get("done"):
        if time.monotonic() >= deadline:
            raise RegistryError(
                f"{service_label} operation {op_name} timed out after {max_wait_seconds:.0f}s"
            )
        time.sleep(_LRO_POLL_INTERVAL_SECONDS)
        current = request_json(session, "GET", op_url, service_label=service_label)
    if current.get("error"):
        raise RegistryError(f"{service_label} operation {op_name} failed: {current['error']}")
    return dict(current.get("response", current))


def resolve_project_number(
    project_id: str | None,
    *,
    warehouse_uri: str | None = None,
) -> str | None:
    """Best-effort resolution of numeric GCP ``project_number`` for Dataplex Console deep links."""
    proj = (project_id or "").strip()
    if not proj or proj.lower().startswith(_SYNTHETIC_PROJECT_PREFIXES):
        return None
    if proj in _PROJECT_NUMBER_CACHE:
        cached = _PROJECT_NUMBER_CACHE[proj]
        return cached or None

    if proj == os.environ.get("SF_PROJECT_ID", "").strip():
        explicit_num = os.environ.get("SF_PROJECT_NUMBER", "").strip()
        if explicit_num.isdigit():
            _PROJECT_NUMBER_CACHE[proj] = explicit_num
            return explicit_num
        ray_att = os.environ.get("SF_RAY_NETWORK_ATTACHMENT", "").strip()
        m = re.match(r"^projects/(\d+)/", ray_att)
        if m:
            _PROJECT_NUMBER_CACHE[proj] = m.group(1)
            return m.group(1)

    bucket_name = f"{proj}-warehouse"
    if warehouse_uri and warehouse_uri.startswith("gs://"):
        raw_bucket = warehouse_uri[len("gs://") :].split("/", 1)[0].strip()
        if raw_bucket:
            bucket_name = raw_bucket

    try:  # pragma: no cover - optional live GCS metadata lookup
        from google.cloud import storage

        bucket = storage.Client(project=proj).get_bucket(bucket_name)
        num = str(bucket.project_number or "").strip()
        if num.isdigit():
            _PROJECT_NUMBER_CACHE[proj] = num
            return num
    except Exception as exc:  # noqa: BLE001 - degrade cleanly to list URL when offline
        logger.debug("Skipping GCS project-number lookup for %s: %s", proj, exc)

    _PROJECT_NUMBER_CACHE[proj] = ""
    return None
