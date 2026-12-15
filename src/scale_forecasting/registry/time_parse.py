"""Shared UTC timestamp parser for registry rows and probe age calculations.

Pure Layer-0 leaf with zero internal dependencies, eliminating the duplicated
``parse_ts`` implementations previously maintained in ``registry/reads.py`` and
``probes/vocabulary.py``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def parse_ts(value: Any) -> datetime | None:
    """Coerce a registry timestamp into a timezone-aware UTC ``datetime``.

    Accepts ``datetime`` instances returned by BigQuery clients or ISO-8601
    strings from JSON-shaped reader dicts and unit tests. Returns ``None`` when
    unparseable so age calculations degrade safely without raising.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)
