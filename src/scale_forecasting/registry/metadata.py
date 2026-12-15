"""Canonical BigQuery table, view, and column descriptions plus metadata sync."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..metrics import METRIC_NAMES
from .descriptions_tables import (
    METRIC_COLUMN_DESCRIPTIONS as METRIC_COLUMN_DESCRIPTIONS,
)
from .descriptions_tables import (
    TABLE_COLUMN_DESCRIPTIONS as TABLE_COLUMN_DESCRIPTIONS,
)
from .descriptions_tables import (
    TABLE_DESCRIPTIONS as TABLE_DESCRIPTIONS,
)
from .descriptions_tables import (
    metric_description as metric_description,
)
from .descriptions_views import (
    VIEW_COLUMN_DESCRIPTIONS as VIEW_COLUMN_DESCRIPTIONS,
)
from .descriptions_views import (
    VIEW_DESCRIPTIONS as VIEW_DESCRIPTIONS,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

COLUMN_DESCRIPTIONS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {**TABLE_COLUMN_DESCRIPTIONS, **VIEW_COLUMN_DESCRIPTIONS}
)


def sql_escape_description(text: str) -> str:
    """Escape ``text`` for a single-quoted BigQuery ``OPTIONS(description='...')`` literal."""
    cleaned = " ".join(text.split())
    return cleaned.replace("\\", "\\\\").replace("'", "\\'")


# Historical columns retained only on pre-v1.0 BigQuery registries (never emitted in fresh DDL,
# documented by `sync_existing_descriptions` so analysts & DataAgents ignore retired fields).
LEGACY_COLUMN_DESCRIPTIONS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "run_registry": MappingProxyType(
            {
                "spark_method": (
                    "Deprecated pre-v1.0 column (unused on current runs); query "
                    "run_jobs.runtime or v_run_jobs.runtime instead."
                ),
            }
        ),
    }
)


def object_description(name: str) -> str:
    """Return the canonical top-level description for a table or view ``name``.

    Raises ``KeyError`` if ``name`` has no registered description.
    """
    if name in TABLE_DESCRIPTIONS:
        return TABLE_DESCRIPTIONS[name]
    if name in VIEW_DESCRIPTIONS:
        return VIEW_DESCRIPTIONS[name]
    raise KeyError(f"Missing top-level description in registry/metadata.py for {name!r}")


def column_description(object_name: str, column_name: str) -> str:
    """Return the canonical description for ``(object_name, column_name)``.

    Raises ``KeyError`` if either ``object_name`` or ``column_name`` is missing so DDL/view
    rendering and unit tests catch unannotated columns immediately.
    """
    cols = COLUMN_DESCRIPTIONS.get(object_name)
    if cols is None:
        raise KeyError(
            f"Missing column description map in registry/metadata.py for {object_name!r}"
        )
    if column_name in cols:
        return cols[column_name]
    if object_name == "forecast_metadata" and column_name in METRIC_NAMES:
        return metric_description(column_name)
    raise KeyError(
        f"Missing column description in registry/metadata.py for {object_name}.{column_name}"
    )


def sync_existing_descriptions(
    client: Any,
    dataset_ref: str,
    object_names: Sequence[str],
) -> list[str]:
    """Idempotently backfill or refresh table/view and column descriptions in BigQuery.

    ``CREATE TABLE IF NOT EXISTS`` is a no-op when a table already exists from an earlier release
    (e.g. ``v1.0.0``–``v1.9.1``). This helper inspects each existing table or view in
    ``dataset_ref`` and patches its top-level ``description`` and ``SchemaField.description``
    entries in a single metadata ``update_table`` call whenever any description is missing or out
    of date. Non-existent tables (such as optional covariate source tables not yet seeded) are
    skipped cleanly.

    Returns the list of table/view names whose metadata was updated.
    """
    from google.api_core import exceptions as gcp_exceptions
    from google.cloud import bigquery

    updated: list[str] = []
    for name in object_names:
        if name not in TABLE_DESCRIPTIONS and name not in VIEW_DESCRIPTIONS:
            continue
        fqn = f"{dataset_ref}.{name}"
        try:
            table_obj = client.get_table(fqn)
        except gcp_exceptions.NotFound:
            continue
        except gcp_exceptions.Forbidden as exc:
            logger.warning(
                "Metadata description sync skipped on read-restricted table %s (%s)", fqn, exc
            )
            continue

        desired_desc = " ".join(object_description(name).split())
        col_map = {
            **LEGACY_COLUMN_DESCRIPTIONS.get(name, {}),
            **COLUMN_DESCRIPTIONS.get(name, {}),
        }

        needs_update = (table_obj.description or "") != desired_desc
        new_schema: list[Any] = []
        for field in table_obj.schema:
            target_col_desc = col_map.get(field.name)
            if (
                target_col_desc is None
                and name == "forecast_metadata"
                and field.name in METRIC_NAMES
            ):
                target_col_desc = metric_description(field.name)
            if target_col_desc is not None:
                clean_col_desc = " ".join(target_col_desc.split())
                if (field.description or "") != clean_col_desc:
                    needs_update = True
                field_dict = field.to_api_repr()
                field_dict["description"] = clean_col_desc
                new_schema.append(bigquery.SchemaField.from_api_repr(field_dict))
            else:
                new_schema.append(field)

        if needs_update:
            table_obj.description = desired_desc
            table_obj.schema = new_schema
            try:
                client.update_table(table_obj, ["description", "schema"])
                updated.append(name)
            except gcp_exceptions.GoogleAPICallError as exc:
                logger.warning(
                    "Metadata description patch via update_table skipped on %s (%s)", fqn, exc
                )
    return updated
