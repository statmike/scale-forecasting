"""BigQuery Conversational Analytics ``DataAgent`` CRUD lifecycle operations."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from ..errors import ConfigError
from ..registry.ddl import REGISTRY_TABLE_NAMES, SOURCE_TABLE_NAMES
from ..registry.metadata import sync_existing_descriptions
from ..registry.tables import bigquery_client, ensure_views
from ..registry.views import VIEW_NAMES
from .context import build_published_context, discover_registry_scope, table_exists
from .contracts import BQAgentRegistration, BQAgentScope, IncludeSourcesMode
from .glossary_sync import sync_knowledge_catalog_glossary
from .identifiers import (
    build_fallback_settings,
    default_agent_id,
    resolve_target_coordinates,
    validate_resource_segment,
)
from .rest import (
    GEMINI_ANALYTICS_BASE_URL,
    build_authorized_session,
    close_session,
    is_http_conflict_error,
    request_json,
    wait_for_lro,
)
from .scans import ensure_knowledge_catalog_scans

if TYPE_CHECKING:
    from ..settings import Settings

logger = logging.getLogger(__name__)


def has_any_registry_object(client: Any, project_id: str, dataset_id: str) -> bool:
    """Return True if at least one canonical registry table or view exists."""
    return any(
        table_exists(client, f"{project_id}.{dataset_id}.{name}")
        for name in (*REGISTRY_TABLE_NAMES, *VIEW_NAMES)
    )


def existing_agent_table_fqns(agent_payload: dict[str, Any]) -> set[str]:
    """Extract allowlisted ``project.dataset.table`` FQNs from an existing agent payload."""
    if not isinstance(agent_payload, dict):
        return set()
    data_agent = agent_payload.get("dataAnalyticsAgent") or {}
    if not isinstance(data_agent, dict):
        return set()
    published = data_agent.get("publishedContext") or {}
    if not isinstance(published, dict):
        return set()
    ds_refs = published.get("datasourceReferences") or {}
    if not isinstance(ds_refs, dict):
        return set()
    bq_refs = ds_refs.get("bq") or {}
    if not isinstance(bq_refs, dict):
        return set()
    refs = bq_refs.get("tableReferences") or ()
    fqns: set[str] = set()
    for ref in refs if isinstance(refs, list) else ():
        if not isinstance(ref, dict):
            continue
        proj = ref.get("projectId")
        ds = ref.get("datasetId")
        tbl = ref.get("tableId")
        if proj and ds and tbl:
            fqns.add(f"{proj}.{ds}.{tbl}")
    return fqns


def ensure_registry_agent(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    agent_id: str | None = None,
    display_name: str | None = None,
    location: str = "global",
    region: str | None = None,
    include_sources: IncludeSourcesMode = "auto",
    source_tables: Sequence[str] | None = None,
    additional_registries: Sequence[str] = (),
    sync_descriptions: bool = True,
    sync_glossary: bool = True,
    run_scans: bool = False,
    settings: Settings | None = None,
    bq_client: Any = None,
    session: Any = None,
    bigquery_client_fn: Callable[[str], Any] | None = None,
    ensure_views_fn: Callable[..., Any] | None = None,
    build_session_fn: Callable[[str], Any] | None = None,
) -> BQAgentRegistration:
    """Idempotently provision or update the BigQuery Conversational Analytics ``DataAgent``."""
    eff_proj, eff_reg_ds, eff_src_ds, eff_region = resolve_target_coordinates(
        project_id=project_id,
        dataset_id=dataset_id,
        region=region,
        settings=settings,
    )
    validate_resource_segment(eff_proj, "project_id")
    validate_resource_segment(location, "location")
    eff_agent_id = validate_resource_segment(
        agent_id or default_agent_id(eff_reg_ds),
        "agent_id",
    )

    bq_factory = bigquery_client_fn if bigquery_client_fn is not None else bigquery_client
    views_fn = ensure_views_fn if ensure_views_fn is not None else ensure_views
    session_factory = build_session_fn if build_session_fn is not None else build_authorized_session

    client = bq_client if bq_client is not None else bq_factory(eff_proj)

    if not has_any_registry_object(client, eff_proj, eff_reg_ds):
        raise ConfigError(
            f"No scale-forecasting registry tables or views found in `{eff_proj}.{eff_reg_ds}`. "
            "Run a forecast job or `Registry().init()` first so the agent is never deployed with "
            "zero tables."
        )

    patched_descriptions: list[str] = []
    if sync_descriptions:
        view_settings = build_fallback_settings(
            project_id=eff_proj,
            registry_dataset_id=eff_reg_ds,
            source_dataset_id=eff_src_ds,
            region=eff_region,
            base_settings=settings,
        )
        if bq_client is None:
            views_fn(settings=view_settings)
        patched_descriptions.extend(
            sync_existing_descriptions(
                client,
                f"{eff_proj}.{eff_reg_ds}",
                (*REGISTRY_TABLE_NAMES, *VIEW_NAMES),
            )
        )
        patched_descriptions.extend(
            sync_existing_descriptions(
                client,
                f"{eff_proj}.{eff_src_ds}",
                (
                    *SOURCE_TABLE_NAMES,
                    "source_series_covariates_iceberg",
                    "source_series_covariates_native",
                ),
            )
        )

    scope: BQAgentScope = discover_registry_scope(
        eff_proj,
        eff_reg_ds,
        include_sources=include_sources,
        source_tables=source_tables,
        default_source_dataset_id=eff_src_ds,
        additional_registries=additional_registries,
        client=client,
    )
    if not scope.registry_tables and not scope.registry_views:
        raise ConfigError(
            f"No scale-forecasting registry tables or views found in `{eff_proj}.{eff_reg_ds}`. "
            "Run `Registry().init()` or `ensure_tables()` first."
        )

    if sync_descriptions and scope.source_tables:
        by_ds: dict[str, list[str]] = {}
        for s_ref in scope.source_tables:
            by_ds.setdefault(f"{s_ref.project_id}.{s_ref.dataset_id}", []).append(s_ref.table_id)
        for ds_ref, tbls in by_ds.items():
            for patched in sync_existing_descriptions(client, ds_ref, tbls):
                if patched not in patched_descriptions:
                    patched_descriptions.append(patched)

    owns_session = session is None
    sess = session if session is not None else session_factory(eff_proj)

    try:
        glossary_name: str | None = None
        if sync_glossary:
            try:
                g_res = sync_knowledge_catalog_glossary(
                    scope,
                    bq_location=eff_region,
                    session=sess,
                )
                glossary_name = str(g_res["glossary_name"])
            except Exception as exc:  # noqa: BLE001 - optional catalog permission degradation
                logger.warning("Knowledge Catalog glossary sync skipped: %s", exc)

        scan_names: list[str] = []
        if run_scans:
            try:
                s_res = ensure_knowledge_catalog_scans(scope, region=eff_region, session=sess)
                scan_names = list(s_res.get("scans_ensured", ()))
            except Exception as exc:  # noqa: BLE001 - optional DataScan permission degradation
                logger.warning("Knowledge Catalog DataScan provisioning skipped: %s", exc)

        published_ctx = build_published_context(scope)
        parent = f"projects/{eff_proj}/locations/{location}"
        agent_name = f"{parent}/dataAgents/{eff_agent_id}"
        agent_url = f"{GEMINI_ANALYTICS_BASE_URL}/{agent_name}"
        agent_payload: dict[str, Any] = {
            "displayName": display_name or f"scale-forecasting Registry Agent ({eff_reg_ds})",
            "description": (
                f"Stateful BigQuery Conversational Analytics Agent over `{eff_proj}.{eff_reg_ds}` "
                f"({len(scope.registry_tables)} registry tables, {len(scope.registry_views)} "
                f"analytical views, and {len(scope.source_tables)} discovered source table(s))."
            ),
            "dataAnalyticsAgent": {
                "publishedContext": published_ctx,
                "stagingContext": published_ctx,
            },
        }
        update_mask = (
            "displayName,description,"
            "dataAnalyticsAgent.publishedContext,"
            "dataAnalyticsAgent.stagingContext"
        )

        existing_agent = request_json(
            sess,
            "GET",
            agent_url,
            allow_not_found=True,
            service_label="BigQuery Conversational Analytics",
        )
        created = existing_agent is None
        if created:
            try:
                resp = request_json(
                    sess,
                    "POST",
                    f"{GEMINI_ANALYTICS_BASE_URL}/{parent}/dataAgents:createSync",
                    params={"dataAgentId": eff_agent_id},
                    json_body=agent_payload,
                    service_label="BigQuery Conversational Analytics",
                )
            except Exception as exc:
                if not is_http_conflict_error(exc):
                    raise
                created = False
                resp = request_json(
                    sess,
                    "PATCH",
                    f"{agent_url}:updateSync",
                    params={"updateMask": update_mask},
                    json_body=agent_payload,
                    service_label="BigQuery Conversational Analytics",
                )
            wait_for_lro(
                sess,
                resp,
                base_url=GEMINI_ANALYTICS_BASE_URL,
                service_label="BigQuery Conversational Analytics",
            )
        else:
            resp = request_json(
                sess,
                "PATCH",
                f"{agent_url}:updateSync",
                params={"updateMask": update_mask},
                json_body=agent_payload,
                service_label="BigQuery Conversational Analytics",
            )
            wait_for_lro(
                sess,
                resp,
                base_url=GEMINI_ANALYTICS_BASE_URL,
                service_label="BigQuery Conversational Analytics",
            )

        return BQAgentRegistration(
            agent_name=agent_name,
            agent_id=eff_agent_id,
            project_id=eff_proj,
            dataset_id=eff_reg_ds,
            location=location,
            created=created,
            scoped_tables=tuple(ref.fqn for ref in scope.registry_tables),
            scoped_views=tuple(ref.fqn for ref in scope.registry_views),
            scoped_sources=tuple(ref.fqn for ref in scope.source_tables),
            descriptions_synced=tuple(patched_descriptions),
            glossary_name=glossary_name,
            data_scans=tuple(scan_names),
        )
    finally:
        if owns_session:
            close_session(sess)


def get_registry_agent(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    agent_id: str | None = None,
    location: str = "global",
    settings: Settings | None = None,
    session: Any = None,
    build_session_fn: Callable[[str], Any] | None = None,
) -> dict[str, Any] | None:
    """Fetch the registered BigQuery ``DataAgent`` metadata, or ``None`` if absent."""
    eff_proj, eff_reg_ds, _, _ = resolve_target_coordinates(
        project_id=project_id,
        dataset_id=dataset_id,
        settings=settings,
    )
    validate_resource_segment(eff_proj, "project_id")
    validate_resource_segment(location, "location")
    eff_agent_id = validate_resource_segment(
        agent_id or default_agent_id(eff_reg_ds),
        "agent_id",
    )
    session_factory = build_session_fn if build_session_fn is not None else build_authorized_session
    owns_session = session is None
    sess = session if session is not None else session_factory(eff_proj)
    try:
        url = (
            f"{GEMINI_ANALYTICS_BASE_URL}/projects/{eff_proj}"
            f"/locations/{location}/dataAgents/{eff_agent_id}"
        )
        res = request_json(
            sess,
            "GET",
            url,
            allow_not_found=True,
            service_label="BigQuery Conversational Analytics",
        )
        return dict(res) if isinstance(res, dict) else None
    finally:
        if owns_session:
            close_session(sess)


def delete_registry_agent(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    agent_id: str | None = None,
    location: str = "global",
    settings: Settings | None = None,
    session: Any = None,
    build_session_fn: Callable[[str], Any] | None = None,
) -> bool:
    """Delete the registered BigQuery ``DataAgent`` if it exists."""
    eff_proj, eff_reg_ds, _, _ = resolve_target_coordinates(
        project_id=project_id,
        dataset_id=dataset_id,
        settings=settings,
    )
    validate_resource_segment(eff_proj, "project_id")
    validate_resource_segment(location, "location")
    eff_agent_id = validate_resource_segment(
        agent_id or default_agent_id(eff_reg_ds),
        "agent_id",
    )
    session_factory = build_session_fn if build_session_fn is not None else build_authorized_session
    owns_session = session is None
    sess = session if session is not None else session_factory(eff_proj)
    try:
        url = (
            f"{GEMINI_ANALYTICS_BASE_URL}/projects/{eff_proj}"
            f"/locations/{location}/dataAgents/{eff_agent_id}"
        )
        existing = request_json(
            sess,
            "GET",
            url,
            allow_not_found=True,
            service_label="BigQuery Conversational Analytics",
        )
        if existing is None:
            return False
        resp = request_json(
            sess,
            "DELETE",
            f"{url}:deleteSync",
            allow_not_found=True,
            service_label="BigQuery Conversational Analytics",
        )
        if resp is None:
            return False
        if isinstance(resp, dict):
            wait_for_lro(
                sess,
                resp,
                base_url=GEMINI_ANALYTICS_BASE_URL,
                service_label="BigQuery Conversational Analytics",
            )
        return True
    finally:
        if owns_session:
            close_session(sess)
