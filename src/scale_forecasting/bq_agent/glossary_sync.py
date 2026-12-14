"""Knowledge Catalog Business Glossary sync over Dataplex REST API."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from .contracts import BQAgentScope
from .glossary_terms import GLOSSARY_TERMS, table_term_links
from .identifiers import default_glossary_id, slug_resource_id, validate_resource_segment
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


def sync_knowledge_catalog_glossary(
    scope: BQAgentScope,
    *,
    glossary_id: str | None = None,
    location: str = "global",
    bq_location: str = "us-central1",
    session: Any = None,
    build_session_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Idempotently provision the Knowledge Catalog Business Glossary, Terms, and EntryLinks."""
    project_id = validate_resource_segment(scope.project_id, "project_id")
    eff_location = validate_resource_segment(location, "location")
    eff_glossary_id = validate_resource_segment(
        glossary_id or default_glossary_id(scope.dataset_id),
        "glossary_id",
    )
    session_factory = build_session_fn if build_session_fn is not None else build_authorized_session
    owns_session = session is None
    sess = session if session is not None else session_factory(project_id)

    try:
        parent = f"projects/{project_id}/locations/{eff_location}"
        glossary_name = f"{parent}/glossaries/{eff_glossary_id}"
        glossary_url = f"{KNOWLEDGE_CATALOG_BASE_URL}/{glossary_name}"
        glossary_body = {
            "displayName": f"scale-forecasting Glossary ({scope.dataset_id})",
            "description": (
                f"Canonical forecasting metrics, FVA stages, bias diagnostics, and lineage terms "
                f"for BigQuery registry {project_id}.{scope.dataset_id}."
            ),
        }

        existing = request_json(
            sess,
            "GET",
            glossary_url,
            allow_not_found=True,
            service_label="Knowledge Catalog",
        )
        if existing is None:
            try:
                op = request_json(
                    sess,
                    "POST",
                    f"{KNOWLEDGE_CATALOG_BASE_URL}/{parent}/glossaries",
                    params={"glossaryId": eff_glossary_id},
                    json_body=glossary_body,
                    service_label="Knowledge Catalog",
                )
            except Exception as exc:
                if not is_http_conflict_error(exc):
                    raise
                op = request_json(
                    sess,
                    "PATCH",
                    glossary_url,
                    params={"updateMask": "displayName,description"},
                    json_body=glossary_body,
                    service_label="Knowledge Catalog",
                )
            wait_for_lro(
                sess, op, base_url=KNOWLEDGE_CATALOG_BASE_URL, service_label="Knowledge Catalog"
            )
        else:
            op = request_json(
                sess,
                "PATCH",
                glossary_url,
                params={"updateMask": "displayName,description"},
                json_body=glossary_body,
                service_label="Knowledge Catalog",
            )
            wait_for_lro(
                sess, op, base_url=KNOWLEDGE_CATALOG_BASE_URL, service_label="Knowledge Catalog"
            )

        synced_terms: list[str] = []
        for spec in GLOSSARY_TERMS:
            term_name = f"{glossary_name}/terms/{spec.term_id}"
            term_url = f"{KNOWLEDGE_CATALOG_BASE_URL}/{term_name}"
            term_body = {
                "parent": glossary_name,
                "displayName": spec.display_name,
                "description": spec.description,
                "labels": dict.fromkeys(spec.labels, "true"),
            }
            existing_term = request_json(
                sess,
                "GET",
                term_url,
                allow_not_found=True,
                service_label="Knowledge Catalog",
            )
            if existing_term is None:
                try:
                    request_json(
                        sess,
                        "POST",
                        f"{KNOWLEDGE_CATALOG_BASE_URL}/{glossary_name}/terms",
                        params={"termId": spec.term_id},
                        json_body=term_body,
                        service_label="Knowledge Catalog",
                    )
                except Exception as exc:
                    if not is_http_conflict_error(exc):
                        raise
                    request_json(
                        sess,
                        "PATCH",
                        term_url,
                        params={"updateMask": "displayName,description,labels"},
                        json_body=term_body,
                        service_label="Knowledge Catalog",
                    )
            else:
                request_json(
                    sess,
                    "PATCH",
                    term_url,
                    params={"updateMask": "displayName,description,labels"},
                    json_body=term_body,
                    service_label="Knowledge Catalog",
                )
            synced_terms.append(spec.term_id)

        scoped_by_table = {
            ref.table_id: ref
            for ref in (*scope.registry_tables, *scope.registry_views)
            if ref.project_id == project_id and ref.dataset_id == scope.dataset_id
        }
        links_by_table = table_term_links(GLOSSARY_TERMS)
        linked_count = 0
        entry_links_parent = (
            f"{KNOWLEDGE_CATALOG_BASE_URL}/{parent}/entryGroups/@dataplex/entryLinks"
        )

        loc_lower = bq_location.strip().lower()
        candidate_bq_locs = [loc_lower]
        if loc_lower.startswith("europe-"):
            multi_region_fallback: str | None = "eu"
        elif loc_lower.startswith("us-"):
            multi_region_fallback = "us"
        else:
            multi_region_fallback = None
        if multi_region_fallback and multi_region_fallback not in candidate_bq_locs:
            candidate_bq_locs.append(multi_region_fallback)

        auth_aborted = False
        for table_id, term_specs in links_by_table.items():
            if auth_aborted:
                break
            ref = scoped_by_table.get(table_id)
            if ref is None:
                continue
            for spec in term_specs:
                if auth_aborted:
                    break
                link_id = slug_resource_id(
                    f"sf-{scope.dataset_id}-{table_id}-{spec.term_id}",
                    fallback="sf-glossary",
                    max_length=60,
                )
                link_url = f"{entry_links_parent}/{link_id}"
                existing_link = request_json(
                    sess,
                    "GET",
                    link_url,
                    allow_not_found=True,
                    service_label="Knowledge Catalog",
                )
                if existing_link is not None:
                    linked_count += 1
                    continue
                term_entry = (
                    f"projects/{project_id}/locations/{eff_location}/entryGroups/@dataplex/entries/"
                    f"projects/{project_id}/locations/{eff_location}/glossaries/{eff_glossary_id}"
                    f"/terms/{spec.term_id}"
                )
                for cand_loc in candidate_bq_locs:
                    bq_entry = (
                        f"projects/{ref.project_id}/locations/{cand_loc}/entryGroups/@bigquery/"
                        f"entries/bigquery.googleapis.com/projects/{ref.project_id}/datasets/"
                        f"{ref.dataset_id}/tables/{ref.table_id}"
                    )
                    link_body = {
                        "entryLinkType": (
                            "projects/dataplex-types/locations/global/entryLinkTypes/definition"
                        ),
                        "entryReferences": [
                            {"name": bq_entry, "type": "SOURCE"},
                            {"name": term_entry, "type": "TARGET"},
                        ],
                    }
                    try:
                        request_json(
                            sess,
                            "POST",
                            entry_links_parent,
                            params={"entryLinkId": link_id},
                            json_body=link_body,
                            service_label="Knowledge Catalog",
                        )
                        linked_count += 1
                        break
                    except Exception as exc:  # noqa: BLE001 - regional fallback or 409 race
                        if is_http_conflict_error(exc):
                            linked_count += 1
                            break
                        if is_systemic_auth_or_api_error(exc):
                            logger.warning(
                                "Aborting remaining Knowledge Catalog EntryLinks due to "
                                "auth/API error: %s",
                                exc,
                            )
                            auth_aborted = True
                            break
                        logger.debug(
                            "Skipping optional Knowledge Catalog EntryLink %s (%s): %s",
                            link_id,
                            cand_loc,
                            exc,
                        )

        return {
            "glossary_name": glossary_name,
            "glossary_id": eff_glossary_id,
            "terms_synced": synced_terms,
            "entry_links_synced": linked_count,
        }
    finally:
        if owns_session:
            close_session(sess)
