"""Backward-compatible facade for forecasting glossary terms and Knowledge Catalog sync."""

from __future__ import annotations

import logging
from typing import Any

from .contracts import BQAgentScope
from .glossary_sync import sync_knowledge_catalog_glossary as _sync_glossary_impl
from .glossary_terms import (
    GLOSSARY_TERMS,
    MAX_LINKS_PER_TABLE,
    GlossaryTermSpec,
    build_context_glossary_terms,
    table_term_links,
)
from .identifiers import default_glossary_id, slug_resource_id
from .rest import build_authorized_session

logger = logging.getLogger(__name__)


def _slug_id(raw: str) -> str:
    """Normalize an identifier to Knowledge Catalog's ``[a-z0-9-]+`` grammar."""
    return slug_resource_id(raw, fallback="sf-glossary", max_length=60)


def sync_knowledge_catalog_glossary(
    scope: BQAgentScope,
    *,
    glossary_id: str | None = None,
    location: str = "global",
    bq_location: str = "us-central1",
    session: Any = None,
) -> dict[str, Any]:
    """Idempotently provision the Knowledge Catalog Business Glossary, Terms, and EntryLinks."""
    return _sync_glossary_impl(
        scope,
        glossary_id=glossary_id,
        location=location,
        bq_location=bq_location,
        session=session,
        build_session_fn=build_authorized_session,
    )


__all__ = [
    "GLOSSARY_TERMS",
    "MAX_LINKS_PER_TABLE",
    "GlossaryTermSpec",
    "build_authorized_session",
    "build_context_glossary_terms",
    "default_glossary_id",
    "sync_knowledge_catalog_glossary",
    "table_term_links",
]
