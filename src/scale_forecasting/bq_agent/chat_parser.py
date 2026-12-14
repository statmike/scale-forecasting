"""Conversational ``:chat`` stream parser and run-ID scope resolver."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from ..errors import ConfigError, RegistryError
from ..registry.reads import read_recent_runs
from .contracts import CROSS_RUN_PHRASES
from .identifiers import build_fallback_settings

if TYPE_CHECKING:
    import pandas as pd

    from ..settings import Settings

logger = logging.getLogger(__name__)

_MAX_RECENT_RUNS_LOOKUP = 100


def parse_chat_messages(raw_payload: Any) -> list[dict[str, Any]]:
    """Normalize a ``:chat`` JSON array, dict, or NDJSON text stream into message dicts."""
    if isinstance(raw_payload, list):
        return [msg for msg in raw_payload if isinstance(msg, dict)]
    if isinstance(raw_payload, dict):
        if "messages" in raw_payload and isinstance(raw_payload["messages"], list):
            return [msg for msg in raw_payload["messages"] if isinstance(msg, dict)]
        return [raw_payload]
    if isinstance(raw_payload, str):
        stripped = raw_payload.strip()
        if not stripped:
            return []
        try:
            decoded = json.loads(stripped)
            return parse_chat_messages(decoded)
        except ValueError:
            msgs: list[dict[str, Any]] = []
            for line in stripped.splitlines():
                cleaned_line = line.strip().rstrip(",")
                if not cleaned_line or cleaned_line in ("[", "]"):
                    continue
                try:
                    item = json.loads(cleaned_line)
                    if isinstance(item, dict):
                        msgs.append(item)
                except ValueError:
                    continue
            return msgs
    return []


def extract_response_artifacts(
    messages: Sequence[dict[str, Any]],
) -> tuple[str, str, pd.DataFrame, dict[str, Any] | None]:
    """Extract ``(answer_text, generated_sql, result_df, chart_spec)`` from messages."""
    import pandas as pd

    final_parts: list[str] = []
    progress_parts: list[str] = []
    error_parts: list[str] = []
    sql = ""
    rows: list[dict[str, Any]] = []
    chart_spec: dict[str, Any] | None = None

    for msg in messages:
        sys_msg = msg.get("systemMessage")
        if not isinstance(sys_msg, dict):
            continue

        text_block = sys_msg.get("text")
        if isinstance(text_block, dict):
            text_type = str(text_block.get("textType") or "FINAL_RESPONSE")
            raw_parts = text_block.get("parts") or ()
            if isinstance(raw_parts, (list, tuple)):
                joined = "".join(str(part) for part in raw_parts if part)
                if joined:
                    if text_type == "FINAL_RESPONSE":
                        final_parts.append(joined)
                    elif text_type != "THOUGHT":
                        progress_parts.append(joined)

        data_block = sys_msg.get("data")
        if isinstance(data_block, dict):
            gen_sql = data_block.get("generatedSql")
            if isinstance(gen_sql, str) and gen_sql.strip():
                sql = gen_sql.strip()
            else:
                matched = data_block.get("matchedQuery")
                if isinstance(matched, dict):
                    example_query = matched.get("exampleQuery")
                    if isinstance(example_query, dict) and isinstance(
                        example_query.get("sqlQuery"), str
                    ):
                        sql = example_query["sqlQuery"].strip()
                if not sql and isinstance(data_block.get("query"), dict):
                    query_sql = data_block["query"].get("sql")
                    if isinstance(query_sql, str) and query_sql.strip():
                        sql = query_sql.strip()
            result_block = data_block.get("result")
            if isinstance(result_block, dict) and isinstance(result_block.get("data"), list):
                new_rows = [row for row in result_block["data"] if isinstance(row, dict)]
                if new_rows:
                    rows = new_rows

        chart_block = sys_msg.get("chart")
        if isinstance(chart_block, dict):
            chart_result = chart_block.get("result")
            if isinstance(chart_result, dict) and isinstance(chart_result.get("vegaConfig"), dict):
                chart_spec = dict(chart_result["vegaConfig"])

        error_block = sys_msg.get("error")
        if isinstance(error_block, dict) and error_block.get("text"):
            error_parts.append(str(error_block["text"]))

    if final_parts:
        answer = "\n\n".join(final_parts)
    else:
        segments: list[str] = []
        if progress_parts:
            segments.append("\n\n".join(progress_parts))
        if error_parts:
            segments.append("Agent reported an error: " + "; ".join(error_parts))
        answer = "\n\n".join(segments)

    df = pd.DataFrame.from_records(rows) if rows else pd.DataFrame()
    return answer.strip(), sql, df, chart_spec


def resolve_registry_run_id(
    run_id: str | None = "latest",
    *,
    question: str = "",
    project_id: str | None = None,
    dataset_id: str | None = None,
    settings: Settings | None = None,
    read_recent_runs_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> str | None:
    """Resolve ``'latest'``, ``'all'``, an exact ``run_id``, or a prefix."""
    if run_id == "all":
        return None
    q_lower = (question or "").lower()
    if (run_id is None or run_id == "latest") and any(
        phrase in q_lower for phrase in CROSS_RUN_PHRASES
    ):
        return None

    eff_settings = settings
    if eff_settings is None and project_id and dataset_id:
        eff_settings = build_fallback_settings(
            project_id=project_id,
            registry_dataset_id=dataset_id,
        )

    reader = read_recent_runs_fn if read_recent_runs_fn is not None else read_recent_runs
    try:
        recent = reader(limit=_MAX_RECENT_RUNS_LOOKUP, settings=eff_settings)
    except (RegistryError, ConfigError) as exc:
        logger.warning(
            "Could not resolve latest run_id (%s); falling back to %s scope",
            exc,
            "cross-run" if run_id in (None, "latest") else run_id,
        )
        return None if run_id in (None, "latest") else run_id
    except Exception as exc:  # noqa: BLE001 - registry may be empty or offline in tests
        logger.warning(
            "Unexpected error reading recent runs (%s); falling back to %s scope",
            exc,
            "cross-run" if run_id in (None, "latest") else run_id,
        )
        return None if run_id in (None, "latest") else run_id

    if not recent:
        return None if run_id in (None, "latest") else run_id

    if run_id in (None, "latest"):
        for row in recent:
            if str(row.get("status", "")).upper() == "COMPLETED":
                return str(row["run_id"])
        return str(recent[0]["run_id"])

    hint = run_id.strip()
    for row in recent:
        if str(row.get("run_id")) == hint:
            return hint
    prefix_rows = [row for row in recent if str(row.get("run_id", "")).startswith(hint)]
    if prefix_rows:
        for row in prefix_rows:
            if str(row.get("status", "")).upper() == "COMPLETED":
                return str(row["run_id"])
        return str(prefix_rows[0]["run_id"])
    return hint
