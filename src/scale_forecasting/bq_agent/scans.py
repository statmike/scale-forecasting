"""Knowledge Catalog DataScan (``DATA_PROFILE`` & ``DATA_DOCUMENTATION``) provisioner."""

from __future__ import annotations

import logging
from typing import Any

from .contracts import BQAgentScope, ScopedTableRef
from .identifiers import default_profile_scan_id, slug_resource_id, validate_resource_segment
from .rest import (
    KNOWLEDGE_CATALOG_BASE_URL,
    build_authorized_session,
    close_session,
    is_http_conflict_error,
    is_systemic_auth_or_api_error,
    request_json,
    wait_for_lro,
)

logger = logging.getLogger(__name__)


def _scan_slug(raw: str) -> str:
    """Normalize a scan ID to Knowledge Catalog's ``[a-z][a-z0-9-]{0,62}`` grammar."""
    return slug_resource_id(raw, fallback="sf-scan", max_length=62)


def _ensure_one_scan(
    session: Any,
    *,
    parent: str,
    scan_id: str,
    scan_body: dict[str, Any],
    trigger_run: bool,
    table_fqn: str,
    label: str,
) -> tuple[str | None, str | None, bool]:
    """Create (idempotently) and optionally trigger one Knowledge Catalog DataScan.

    Returns ``(scan_name_or_None, triggered_job_or_None, systemic_abort)``.
    """
    scans_collection_url = f"{KNOWLEDGE_CATALOG_BASE_URL}/{parent}/dataScans"
    scan_name = f"{parent}/dataScans/{scan_id}"
    scan_url = f"{KNOWLEDGE_CATALOG_BASE_URL}/{scan_name}"

    try:
        existing = request_json(
            session,
            "GET",
            scan_url,
            allow_not_found=True,
            service_label=label,
        )
        if existing is None:
            try:
                op = request_json(
                    session,
                    "POST",
                    scans_collection_url,
                    params={"dataScanId": scan_id},
                    json_body=scan_body,
                    service_label=label,
                )
                wait_for_lro(
                    session,
                    op,
                    base_url=KNOWLEDGE_CATALOG_BASE_URL,
                    service_label=label,
                )
            except Exception as exc:
                if not is_http_conflict_error(exc):
                    raise
    except Exception as exc:  # noqa: BLE001 - external/Iceberg or auth degradation
        if is_systemic_auth_or_api_error(exc):
            logger.warning("%s aborted due to systemic auth/API error: %s", label, exc)
            return None, None, True
        logger.debug("%s creation skipped for %s: %s", label, table_fqn, exc)
        return None, None, False

    triggered_job: str | None = None
    if trigger_run:
        try:
            run_resp = request_json(
                session,
                "POST",
                f"{scan_url}:run",
                json_body={},
                service_label=label,
            )
            job_blk = run_resp.get("job") if isinstance(run_resp, dict) else None
            triggered_job = str(
                job_blk.get("name", scan_name) if isinstance(job_blk, dict) else scan_name
            )
        except Exception as exc:  # noqa: BLE001 - concurrent scan already active is safe
            logger.debug(
                "%s trigger skipped for %s (may already be running): %s",
                label,
                scan_id,
                exc,
            )
    return scan_name, triggered_job, False


def _profile_scan_body(ref: ScopedTableRef, resource_uri: str) -> dict[str, Any]:
    return {
        "displayName": f"scale-forecasting Profile ({ref.dataset_id}.{ref.table_id})",
        "description": (
            f"Automated Knowledge Catalog data profile scan for {ref.fqn} "
            "(published to Knowledge Catalog for BigQuery Data Agents)."
        ),
        "data": {"resource": resource_uri},
        "dataProfileSpec": {
            "samplingPercent": 100.0,
            "catalogPublishingEnabled": True,
        },
        "executionSpec": {"trigger": {"onDemand": {}}},
    }


def _doc_scan_body(ref: ScopedTableRef, resource_uri: str) -> dict[str, Any]:
    return {
        "displayName": f"scale-forecasting Docs ({ref.dataset_id}.{ref.table_id})",
        "data": {"resource": resource_uri},
        "dataDocumentationSpec": {"catalogPublishingEnabled": True},
        "executionSpec": {"trigger": {"onDemand": {}}},
    }


def ensure_knowledge_catalog_scans(
    scope: BQAgentScope,
    *,
    region: str = "us-central1",
    trigger_run: bool = True,
    include_documentation_scan: bool = False,
    max_source_tables: int = 10,
    session: Any = None,
) -> dict[str, Any]:
    """Idempotently create (and optionally trigger) Knowledge Catalog DataProfile scans."""
    project_id = validate_resource_segment(scope.project_id, "project_id")
    eff_region = validate_resource_segment(region, "region")
    owns_session = session is None
    sess = session if session is not None else build_authorized_session(project_id)
    parent = f"projects/{project_id}/locations/{eff_region}"

    ensured_scans: list[str] = []
    triggered_jobs: list[str] = []
    skipped_tables: list[str] = []

    target_tables = (*scope.registry_tables, *scope.source_tables[: max(0, max_source_tables)])

    try:
        for ref in target_tables:
            resource_uri = (
                f"//bigquery.googleapis.com/projects/{ref.project_id}"
                f"/datasets/{ref.dataset_id}/tables/{ref.table_id}"
            )
            prof_id = default_profile_scan_id(ref.dataset_id, ref.table_id)
            scan_name, job_name, aborted = _ensure_one_scan(
                sess,
                parent=parent,
                scan_id=prof_id,
                scan_body=_profile_scan_body(ref, resource_uri),
                trigger_run=trigger_run,
                table_fqn=ref.fqn,
                label="Knowledge Catalog DataScan",
            )
            if aborted:
                skipped_tables.append(ref.fqn)
                break
            if scan_name is None:
                skipped_tables.append(ref.fqn)
                continue
            ensured_scans.append(scan_name)
            if job_name is not None:
                triggered_jobs.append(job_name)

            if include_documentation_scan:
                doc_id = _scan_slug(f"sf-doc-{ref.dataset_id}-{ref.table_id}")
                doc_name, doc_job, doc_aborted = _ensure_one_scan(
                    sess,
                    parent=parent,
                    scan_id=doc_id,
                    scan_body=_doc_scan_body(ref, resource_uri),
                    trigger_run=trigger_run,
                    table_fqn=ref.fqn,
                    label="Knowledge Catalog DataScan",
                )
                if doc_aborted:
                    break
                if doc_name is not None:
                    ensured_scans.append(doc_name)
                if doc_job is not None:
                    triggered_jobs.append(doc_job)

        return {
            "region": eff_region,
            "scans_ensured": ensured_scans,
            "jobs_triggered": triggered_jobs,
            "skipped_tables": skipped_tables,
        }
    finally:
        if owns_session:
            close_session(sess)
