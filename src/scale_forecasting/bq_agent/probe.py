"""Non-raising pre-flight readiness probe for Knowledge Catalog & BigQuery Agent."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from ..errors import ConfigError, is_importable
from .contracts import BQAgentProbeResult
from .identifiers import (
    default_agent_id,
    default_glossary_id,
    resolve_target_coordinates,
    validate_resource_segment,
)
from .rest import (
    GEMINI_ANALYTICS_BASE_URL,
    KNOWLEDGE_CATALOG_BASE_URL,
    build_authorized_session,
    close_session,
    sanitize_http_error_body,
)

if TYPE_CHECKING:
    from ..settings import Settings

logger = logging.getLogger(__name__)

_DEFAULT_PROBE_TIMEOUT_SECONDS = 15.0
_MAX_ERROR_PREVIEW_CHARS = 240


def _build_enablement_hint(project_id: str, missing_apis: list[str], *, iam_denied: bool) -> str:
    """Render an actionable CLI/Terraform setup hint when an API or IAM role is missing."""
    parts: list[str] = []
    if missing_apis:
        apis_str = " ".join(missing_apis)
        parts.append(
            f"Enable required Google Cloud APIs: `gcloud services enable {apis_str} "
            f"--project={project_id}` (or apply `terraform/main` with "
            "`enable_bq_agent = true`)."
        )
    if iam_denied:
        parts.append(
            "Grant Conversational Analytics & Knowledge Catalog roles (`roles/geminidataanalytics"
            ".dataAgentOwner`, `roles/cloudaicompanion.user`, `roles/dataplex.catalogEditor`) to "
            "the active caller or service account."
        )
    return " ".join(parts)


def probe_bq_agent_access(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    agent_id: str | None = None,
    location: str = "global",
    region: str | None = None,
    settings: Settings | None = None,
    session: Any = None,
    timeout: float = _DEFAULT_PROBE_TIMEOUT_SECONDS,
) -> BQAgentProbeResult:
    """Check BigQuery ``DataAgent`` & Knowledge Catalog readiness without raising."""
    if session is None and not (
        is_importable("google.auth")
        and is_importable("google.auth.transport.requests")
        and is_importable("requests")
    ):
        return BQAgentProbeResult(
            ready=False,
            conversational_api_ready=False,
            knowledge_catalog_ready=False,
            agent_registered=False,
            location=location,
            reason="Optional [gcp] extra is not installed.",
            setup_hint='Install Google Cloud dependencies: pip install "scale-forecasting[gcp]"',
        )

    eff_proj: str | None = None
    eff_ds: str | None = None
    try:
        eff_proj, eff_ds, _, _ = resolve_target_coordinates(
            project_id=project_id,
            dataset_id=dataset_id,
            region=region,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001 - fall back to bare env inspection when SF_* is partial
        logger.debug("Falling back to bare environment coordinates for BQ agent probe: %s", exc)
        eff_proj = (
            project_id
            or os.environ.get("SF_PROJECT_ID")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("GCLOUD_PROJECT")
            or ""
        ).strip() or None
        eff_ds = (
            dataset_id
            or os.environ.get("SF_REGISTRY_DATASET_ID")
            or os.environ.get("SF_DATASET_ID")
            or "scale_forecasting"
        )

    if not eff_proj:
        return BQAgentProbeResult(
            ready=False,
            conversational_api_ready=False,
            knowledge_catalog_ready=False,
            agent_registered=False,
            dataset_id=eff_ds,
            location=location,
            reason="No Google Cloud project_id configured in Settings or environment.",
            setup_hint=(
                "Set SF_PROJECT_ID (or pass project_id='your-gcp-project-id') and run "
                "`gcloud auth application-default login`."
            ),
        )

    resolved_ds = eff_ds or "scale_forecasting"
    eff_agent_id = agent_id or default_agent_id(resolved_ds)
    try:
        validate_resource_segment(eff_proj, "project_id")
        validate_resource_segment(location, "location")
        validate_resource_segment(eff_agent_id, "agent_id")
    except ConfigError as exc:
        return BQAgentProbeResult(
            ready=False,
            conversational_api_ready=False,
            knowledge_catalog_ready=False,
            agent_registered=False,
            project_id=eff_proj,
            dataset_id=resolved_ds,
            location=location,
            agent_id=eff_agent_id,
            reason=str(exc),
        )

    expected_name = f"projects/{eff_proj}/locations/{location}/dataAgents/{eff_agent_id}"
    owns_session = session is None
    try:
        sess = session if session is not None else build_authorized_session(eff_proj)
    except Exception as exc:  # noqa: BLE001 - non-raising ADC check
        logger.debug("ADC session creation failed during BQ agent probe: %s", exc)
        return BQAgentProbeResult(
            ready=False,
            conversational_api_ready=False,
            knowledge_catalog_ready=False,
            agent_registered=False,
            project_id=eff_proj,
            dataset_id=resolved_ds,
            location=location,
            agent_id=eff_agent_id,
            reason=f"Application Default Credentials unavailable: {exc}",
            setup_hint="Authenticate locally via `gcloud auth application-default login`.",
        )

    try:
        missing_apis: list[str] = []
        iam_denied = False
        conv_ready = False
        agent_registered = False
        resolved_agent_name: str | None = None
        conv_error_detail = ""

        agent_url = f"{GEMINI_ANALYTICS_BASE_URL}/{expected_name}"
        try:
            resp = sess.request(method="GET", url=agent_url, timeout=timeout)
            code = int(resp.status_code)
            if code == 200:
                raw_text = (getattr(resp, "text", "") or "").strip()
                body = resp.json() if raw_text else {}
                if not isinstance(body, dict):
                    raise ValueError(f"Expected JSON object from DataAgent GET, got {type(body)}")
                resolved_agent_name = str(body.get("name") or expected_name)
                conv_ready = True
                agent_registered = True
            elif code == 404:
                conv_ready = True
                agent_registered = False
            else:
                conv_error_detail = sanitize_http_error_body(
                    getattr(resp, "text", ""), max_chars=_MAX_ERROR_PREVIEW_CHARS
                )
                if (
                    "SERVICE_DISABLED" in conv_error_detail
                    or "has not been used" in conv_error_detail
                ):
                    missing_apis.extend(
                        ["geminidataanalytics.googleapis.com", "cloudaicompanion.googleapis.com"]
                    )
                elif code in (401, 403):
                    iam_denied = True
        except Exception as exc:  # noqa: BLE001 - network / JSON / transport probe guard
            conv_ready = False
            agent_registered = False
            resolved_agent_name = None
            conv_error_detail = str(exc)
            logger.debug("DataAgent readiness GET failed for %s: %s", expected_name, exc)

        kc_ready = False
        glossary_id = default_glossary_id(resolved_ds)
        glossary_url = (
            f"{KNOWLEDGE_CATALOG_BASE_URL}/projects/{eff_proj}/locations/global/"
            f"glossaries/{glossary_id}"
        )
        try:
            kc_resp = sess.request(method="GET", url=glossary_url, timeout=timeout)
            kc_code = int(kc_resp.status_code)
            if kc_code in (200, 404):
                kc_ready = True
            else:
                kc_text = (getattr(kc_resp, "text", "") or "").strip()
                if "SERVICE_DISABLED" in kc_text or "has not been used" in kc_text:
                    missing_apis.append("dataplex.googleapis.com")
        except Exception as exc:  # noqa: BLE001 - optional catalog probe guard
            logger.debug("Knowledge Catalog readiness probe failed: %s", exc)
            kc_ready = False

        if conv_ready:
            status_note = (
                "registered" if agent_registered else "not yet created (ready to provision)"
            )
            kc_note = (
                "Knowledge Catalog API ready"
                if kc_ready
                else "Knowledge Catalog API unavailable (glossary sync will be skipped)"
            )
            return BQAgentProbeResult(
                ready=True,
                conversational_api_ready=True,
                knowledge_catalog_ready=kc_ready,
                agent_registered=agent_registered,
                project_id=eff_proj,
                dataset_id=resolved_ds,
                location=location,
                agent_id=eff_agent_id,
                agent_name=resolved_agent_name,
                missing_apis=tuple(missing_apis),
                reason=f"BigQuery Conversational Analytics API ready ({status_note}); {kc_note}.",
                setup_hint=(
                    _build_enablement_hint(eff_proj, missing_apis, iam_denied=False)
                    if missing_apis
                    else ""
                ),
            )

        hint = _build_enablement_hint(eff_proj, missing_apis, iam_denied=iam_denied)
        return BQAgentProbeResult(
            ready=False,
            conversational_api_ready=False,
            knowledge_catalog_ready=kc_ready,
            agent_registered=False,
            project_id=eff_proj,
            dataset_id=resolved_ds,
            location=location,
            agent_id=eff_agent_id,
            missing_apis=tuple(missing_apis),
            reason=(
                f"BigQuery Conversational Analytics API is not ready on `{eff_proj}`: "
                f"{conv_error_detail[:_MAX_ERROR_PREVIEW_CHARS] or 'unreachable'}"
            ),
            setup_hint=hint,
        )
    finally:
        if owns_session:
            close_session(sess)
