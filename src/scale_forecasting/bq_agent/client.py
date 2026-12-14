"""Backward-compatible facade for BigQuery Registry ``DataAgent`` lifecycle & chat.

Re-exports all contracts, parsers, CRUD operations, and ``BQChatSession`` from
``contracts``, ``identifiers``, ``chat_parser``, ``agent_lifecycle``, and
``conversation`` while preserving module-level monkeypatch hooks for unit tests.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ..registry.reads import read_recent_runs
from ..registry.tables import bigquery_client, ensure_views
from .agent_lifecycle import (
    delete_registry_agent as _delete_registry_agent_impl,
)
from .agent_lifecycle import (
    ensure_registry_agent as _ensure_registry_agent_impl,
)
from .agent_lifecycle import (
    existing_agent_table_fqns as _existing_agent_table_fqns,
)
from .agent_lifecycle import (
    get_registry_agent as _get_registry_agent_impl,
)
from .agent_lifecycle import (
    has_any_registry_object as _has_any_registry_object,
)
from .chat_parser import (
    extract_response_artifacts,
    parse_chat_messages,
)
from .chat_parser import (
    resolve_registry_run_id as _resolve_registry_run_id_impl,
)
from .contracts import (
    CROSS_RUN_PHRASES as _CROSS_RUN_PHRASES,
)
from .contracts import (
    STARTER_QUESTIONS,
    BQAgentRegistration,
    BQAgentResponse,
    IncludeSourcesMode,
)
from .conversation import BQChatSession as _BaseBQChatSession
from .conversation import ask_registry as _ask_registry_impl
from .identifiers import default_agent_id, resolve_target_coordinates
from .rest import build_authorized_session

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..settings import Settings


def resolve_registry_run_id(
    run_id: str | None = "latest",
    *,
    question: str = "",
    project_id: str | None = None,
    dataset_id: str | None = None,
    settings: Settings | None = None,
) -> str | None:
    """Resolve ``'latest'``, ``'all'``, an exact ``run_id``, or a prefix."""
    return _resolve_registry_run_id_impl(
        run_id,
        question=question,
        project_id=project_id,
        dataset_id=dataset_id,
        settings=settings,
        read_recent_runs_fn=read_recent_runs,
    )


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
) -> BQAgentRegistration:
    """Idempotently provision or update the BigQuery Conversational Analytics ``DataAgent``."""
    return _ensure_registry_agent_impl(
        project_id=project_id,
        dataset_id=dataset_id,
        agent_id=agent_id,
        display_name=display_name,
        location=location,
        region=region,
        include_sources=include_sources,
        source_tables=source_tables,
        additional_registries=additional_registries,
        sync_descriptions=sync_descriptions,
        sync_glossary=sync_glossary,
        run_scans=run_scans,
        settings=settings,
        bq_client=bq_client,
        session=session,
        bigquery_client_fn=bigquery_client,
        ensure_views_fn=ensure_views,
        build_session_fn=build_authorized_session,
    )


def get_registry_agent(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    agent_id: str | None = None,
    location: str = "global",
    settings: Settings | None = None,
    session: Any = None,
) -> dict[str, Any] | None:
    """Fetch registered BigQuery ``DataAgent`` metadata, or ``None`` if absent."""
    return _get_registry_agent_impl(
        project_id=project_id,
        dataset_id=dataset_id,
        agent_id=agent_id,
        location=location,
        settings=settings,
        session=session,
        build_session_fn=build_authorized_session,
    )


def delete_registry_agent(
    *,
    project_id: str | None = None,
    dataset_id: str | None = None,
    agent_id: str | None = None,
    location: str = "global",
    settings: Settings | None = None,
    session: Any = None,
) -> bool:
    """Delete the registered BigQuery ``DataAgent`` if it exists."""
    return _delete_registry_agent_impl(
        project_id=project_id,
        dataset_id=dataset_id,
        agent_id=agent_id,
        location=location,
        settings=settings,
        session=session,
        build_session_fn=build_authorized_session,
    )


def ask_registry(
    question: str,
    *,
    run_id: str | None = "latest",
    conversation_id: str | None = None,
    conversation_title: str | None = None,
    stateful: bool = True,
    auto_ensure_agent: bool = True,
    project_id: str | None = None,
    dataset_id: str | None = None,
    agent_id: str | None = None,
    location: str = "global",
    region: str | None = None,
    settings: Settings | None = None,
    bq_client: Any = None,
    session: Any = None,
) -> BQAgentResponse:
    """Ask a natural-language question against a registered BigQuery ``DataAgent``."""
    return _ask_registry_impl(
        question,
        run_id=run_id,
        conversation_id=conversation_id,
        conversation_title=conversation_title,
        stateful=stateful,
        auto_ensure_agent=auto_ensure_agent,
        project_id=project_id,
        dataset_id=dataset_id,
        agent_id=agent_id,
        location=location,
        region=region,
        settings=settings,
        bq_client=bq_client,
        session=session,
        ensure_agent_fn=ensure_registry_agent,
        read_recent_runs_fn=read_recent_runs,
        build_session_fn=build_authorized_session,
    )


class BQChatSession(_BaseBQChatSession):
    """Facade subclass forwarding through module-level ``client`` hooks."""

    def _build_session(self, project_id: str) -> Any:
        return build_authorized_session(project_id)

    def _invoke_ask_registry(self, question: str, **kwargs: Any) -> BQAgentResponse:
        return ask_registry(question, **kwargs)


__all__ = [
    "STARTER_QUESTIONS",
    "_CROSS_RUN_PHRASES",
    "BQAgentRegistration",
    "BQAgentResponse",
    "BQChatSession",
    "_existing_agent_table_fqns",
    "_has_any_registry_object",
    "ask_registry",
    "default_agent_id",
    "delete_registry_agent",
    "ensure_registry_agent",
    "extract_response_artifacts",
    "get_registry_agent",
    "parse_chat_messages",
    "resolve_registry_run_id",
    "resolve_target_coordinates",
]
