"""Authenticated Google Cloud REST transport for Knowledge Catalog & Data Agents.

Provides retry-capable JSON requests, deadline-aware LRO polling, bounded error
body redaction, and a thread-safe project-number lookup cache.
"""

from __future__ import annotations

import logging
import os
import random
import re
import threading
import time
from typing import Any

from ..errors import ConfigError, RegistryError, require_modules

logger = logging.getLogger(__name__)

GEMINI_ANALYTICS_BASE_URL = "https://geminidataanalytics.googleapis.com/v1"
KNOWLEDGE_CATALOG_BASE_URL = "https://dataplex.googleapis.com/v1"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

_DEFAULT_TIMEOUT_SECONDS = 120.0
_LRO_POLL_INTERVAL_SECONDS = 1.5
_LRO_MAX_WAIT_SECONDS = 90.0
_MAX_RETRY_ATTEMPTS = 3
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})
_RETRY_BACKOFF_BASE_SECONDS = 0.5
_MAX_ERROR_BODY_CHARS = 512
_MAX_PROJECT_NUMBER_CACHE_ENTRIES = 128
_SYNTHETIC_PROJECT_PREFIXES: tuple[str, ...] = (
    "your-",
    "test-",
    "test_",
    "demo-",
    "fake-",
    "example",
)
_BEARER_TOKEN_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]+", re.IGNORECASE)

# Lowercase thread-safe runtime cache (never negatively caches transient errors).
_project_number_lock = threading.Lock()
_project_number_cache: dict[str, str] = {}


def sanitize_http_error_body(raw_text: str, *, max_chars: int = _MAX_ERROR_BODY_CHARS) -> str:
    """Truncate and redact raw HTTP error bodies before surfacing in exceptions."""
    collapsed = " ".join((raw_text or "").strip().split())
    redacted = _BEARER_TOKEN_RE.sub(r"\1<REDACTED>", collapsed)
    if len(redacted) <= max_chars:
        return redacted
    return f"{redacted[:max_chars]}... [truncated]"


def is_systemic_auth_or_api_error(exc: BaseException) -> bool:
    """Return True when an error signals 401/403 IAM denial or SERVICE_DISABLED."""
    text = str(exc)
    return (
        "(HTTP 401)" in text
        or "(HTTP 403)" in text
        or "SERVICE_DISABLED" in text
        or "has not been used" in text
    )


def is_http_conflict_error(exc: BaseException) -> bool:
    """Return True when a ``RegistryError`` wraps an HTTP 409 ALREADY_EXISTS response."""
    text = str(exc)
    return "(HTTP 409)" in text or "ALREADY_EXISTS" in text


def build_authorized_session(project_id: str) -> Any:  # pragma: no cover - GCP auth boundary
    """Build an ADC ``AuthorizedSession`` billing API quota against ``project_id``."""
    clean_project = (project_id or "").strip()
    if not clean_project:
        raise ConfigError("project_id must be a non-empty string when building an HTTP session.")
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
            "x-goog-user-project": clean_project,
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
    """Return ``(requests.RequestException,)`` when ``requests`` is installed."""
    try:
        import requests

        return (requests.RequestException,)
    except ImportError:
        return ()


def service_disabled_hint(status_code: int, detail: str) -> str:
    """Return an API-enablement hint on HTTP 403 ``SERVICE_DISABLED`` responses."""
    if status_code == 403 and ("SERVICE_DISABLED" in detail or "has not been used" in detail):
        return (
            " Ensure geminidataanalytics.googleapis.com, cloudaicompanion.googleapis.com, "
            "and dataplex.googleapis.com are enabled on the target project (or apply the "
            "updated terraform/main module with enable_bq_agent = true)."
        )
    return ""


def _retry_delay_seconds(attempt: int, response: Any = None) -> float:
    """Compute bounded retry delay honoring numeric ``Retry-After`` headers."""
    headers = getattr(response, "headers", None)
    if headers and hasattr(headers, "get"):
        raw_after = headers.get("Retry-After")
        if raw_after is not None:
            try:
                parsed = float(raw_after)
                if 0.0 <= parsed <= 30.0:
                    return parsed
            except (TypeError, ValueError):
                logger.debug("Ignoring non-numeric Retry-After header %r", raw_after)
    jitter = random.uniform(0.0, 0.25)
    return float(_RETRY_BACKOFF_BASE_SECONDS * (2**attempt) + jitter)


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
    max_attempts: int = _MAX_RETRY_ATTEMPTS,
) -> Any:
    """Execute an authenticated JSON HTTP request with bounded transient retries."""
    retry_exc_types = request_exception_types()
    eff_attempts = max(1, int(max_attempts))
    upper_method = method.upper()
    allow_retry = upper_method in ("GET", "PATCH", "DELETE") or url.endswith(":chat")

    response: Any = None
    for attempt in range(eff_attempts):
        try:
            response = session.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                timeout=timeout,
            )
        except retry_exc_types as exc:
            if allow_retry and attempt + 1 < eff_attempts:
                delay = _retry_delay_seconds(attempt)
                logger.debug(
                    "%s %s %s transient transport error (%s); retrying in %.2fs",
                    service_label,
                    method,
                    url,
                    exc,
                    delay,
                )
                time.sleep(delay)
                continue
            raise RegistryError(
                f"{service_label} {method} {url} network/transport error: {exc}"
            ) from exc

        status_code = int(response.status_code)
        if allow_not_found and status_code == 404:
            return None
        if status_code in _RETRYABLE_STATUS_CODES and allow_retry and attempt + 1 < eff_attempts:
            delay = _retry_delay_seconds(attempt, response)
            logger.debug(
                "%s %s %s returned HTTP %d; retrying in %.2fs",
                service_label,
                method,
                url,
                status_code,
                delay,
            )
            time.sleep(delay)
            continue
        break

    if response is None:
        raise RegistryError(f"{service_label} {method} {url} produced no HTTP response.")
    status_code = int(response.status_code)
    if status_code >= 400:
        detail = sanitize_http_error_body(getattr(response, "text", ""))
        hint = service_disabled_hint(status_code, detail)
        raise RegistryError(
            f"{service_label} {method} {url} failed (HTTP {status_code}): {detail}{hint}"
        )
    text = getattr(response, "text", "") or ""
    if not text.strip():
        return {}
    try:
        return response.json()
    except ValueError as exc:
        preview = sanitize_http_error_body(text, max_chars=240)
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
        resp_body = operation.get("response")
        return dict(resp_body) if isinstance(resp_body, dict) else dict(operation)

    op_name = str(operation["name"]).lstrip("/")
    op_url = f"{base_url}/{op_name}"
    deadline = time.monotonic() + max_wait_seconds
    current = operation
    while not current.get("done"):
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise RegistryError(
                f"{service_label} operation {op_name} timed out after {max_wait_seconds:.0f}s"
            )
        sleep_for = min(_LRO_POLL_INTERVAL_SECONDS, remaining)
        if sleep_for > 0.0:
            time.sleep(sleep_for)
        req_remaining = deadline - time.monotonic()
        if req_remaining <= 0.0:
            raise RegistryError(
                f"{service_label} operation {op_name} timed out after {max_wait_seconds:.0f}s"
            )
        current = request_json(
            session,
            "GET",
            op_url,
            timeout=min(_DEFAULT_TIMEOUT_SECONDS, max(1.0, req_remaining)),
            service_label=service_label,
        )
    if current.get("error"):
        raise RegistryError(f"{service_label} operation {op_name} failed: {current['error']}")
    resp_body = current.get("response")
    return dict(resp_body) if isinstance(resp_body, dict) else dict(current)


def resolve_project_number(
    project_id: str | None,
    *,
    warehouse_uri: str | None = None,
) -> str | None:
    """Best-effort resolution of numeric GCP ``project_number`` for Console deep links."""
    proj = (project_id or "").strip()
    if not proj or proj.lower().startswith(_SYNTHETIC_PROJECT_PREFIXES):
        return None
    with _project_number_lock:
        if proj in _project_number_cache:
            return _project_number_cache[proj]

    resolved_num: str | None = None
    if proj == os.environ.get("SF_PROJECT_ID", "").strip():
        explicit_num = os.environ.get("SF_PROJECT_NUMBER", "").strip()
        if explicit_num.isdigit():
            resolved_num = explicit_num
        else:
            ray_att = os.environ.get("SF_RAY_NETWORK_ATTACHMENT", "").strip()
            match = re.match(r"^projects/(\d+)/", ray_att)
            if match:
                resolved_num = match.group(1)

    if resolved_num is None:
        bucket_name = f"{proj}-warehouse"
        if warehouse_uri and warehouse_uri.startswith("gs://"):
            raw_bucket = warehouse_uri[len("gs://") :].split("/", 1)[0].strip()
            if raw_bucket:
                bucket_name = raw_bucket
        client = None
        try:  # pragma: no cover - optional live GCS metadata lookup
            from google.cloud import storage

            client = storage.Client(project=proj)
            bucket = client.get_bucket(bucket_name)
            num = str(bucket.project_number or "").strip()
            if num.isdigit():
                resolved_num = num
        except Exception as exc:  # noqa: BLE001 - degrade cleanly to list URL when offline
            logger.debug("Skipping GCS project-number lookup for %s: %s", proj, exc)
        finally:
            if client is not None:
                close_session(client)

    if resolved_num is not None:
        with _project_number_lock:
            if len(_project_number_cache) >= _MAX_PROJECT_NUMBER_CACHE_ENTRIES:
                _project_number_cache.clear()
            _project_number_cache[proj] = resolved_num
    return resolved_num
