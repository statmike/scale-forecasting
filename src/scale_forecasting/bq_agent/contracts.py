"""Shared immutable data contracts for ``scale_forecasting.bq_agent`` (Layer-1 leaf).

Isolates all value objects (``ScopedTableRef``, ``BQAgentScope``,
``BQAgentRegistration``, ``BQAgentResponse``, ``GlossaryTermSpec``,
``GoldenQuery``, ``BQAgentProbeResult``) so ``context``, ``glossary_terms``,
``scans``, ``offline``, ``probe``, ``agent_lifecycle``, and ``conversation``
form a strict DAG with zero runtime or static cycles.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlencode

from .identifiers import validate_bq_identifier_part

if TYPE_CHECKING:
    import pandas as pd

logger = logging.getLogger(__name__)

IncludeSourcesMode = Literal["auto", "none", "explicit"]

_MAX_RESPONSE_PREVIEW_ROWS = 100
_MAX_PLOT_TITLE_CHARS = 72
_PLOT_FIGSIZE: tuple[float, float] = (9.0, 4.5)
_PLOT_PRIMARY_COLOR = "#1A73E8"

CROSS_RUN_PHRASES: tuple[str, ...] = (
    "recent runs",
    "all runs",
    "across runs",
    "how many runs",
    "list runs",
    "compare runs",
    "which source tables",
)

_STEP_LIKE_COLUMNS: frozenset[str] = frozenset(
    {"horizon_step", "step", "rank", "fold_id", "n_series", "n_cells"}
)
_STEP_AXIS_COLUMNS: frozenset[str] = frozenset(
    {"horizon_step", "ds", "forecast_date", "date", "step"}
)

STARTER_QUESTIONS: tuple[str, ...] = (
    (
        "Which model won on comparable WAPE and what was the Forecast Value Added (FVA) "
        "lift over naive_seasonal?"
    ),
    (
        "On that winning model, which series have directional bias or Brown "
        "tracking-signal exceptions?"
    ),
    (
        "How does forecast accuracy decay from day 1 to day 14, and which promo or "
        "holiday covariates mattered most?"
    ),
    "Compare recent runs in v_run_summary including our 100,000-series benchmark runs.",
)


def sanitize_json_value(value: Any) -> Any:
    """Recursively convert non-finite floats, NumPy scalars, and NA values to RFC 8259 JSON."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): sanitize_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json_value(item) for item in value]
    # Handle NumPy/Pandas scalars without eagerly importing numpy or pandas.
    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_json_value(value.item())
        except (TypeError, ValueError):
            return str(value)
    if type(value).__name__ in ("NAType", "NaTType"):
        return None
    if hasattr(value, "isoformat") and callable(value.isoformat):
        try:
            iso_text = str(value.isoformat())
            return None if iso_text == "NaT" else iso_text
        except ValueError:
            return None
    return value


@dataclass(frozen=True)
class ScopedTableRef:
    """One verified BigQuery table or view included in the ``DataAgent`` scope."""

    project_id: str
    dataset_id: str
    table_id: str
    role: Literal["registry_table", "registry_view", "source_table"]

    def __post_init__(self) -> None:
        validate_bq_identifier_part(self.project_id, "project_id")
        validate_bq_identifier_part(self.dataset_id, "dataset_id")
        validate_bq_identifier_part(self.table_id, "table_id")

    @property
    def fqn(self) -> str:
        """Fully qualified ``project.dataset.table`` identifier."""
        return f"{self.project_id}.{self.dataset_id}.{self.table_id}"

    def to_api_ref(self) -> dict[str, str]:
        """Return the ``geminidataanalytics`` BigQuery table reference object."""
        return {
            "projectId": self.project_id,
            "datasetId": self.dataset_id,
            "tableId": self.table_id,
        }


@dataclass(frozen=True)
class BQAgentScope:
    """Resolved strict scope for a BigQuery Registry ``DataAgent``."""

    project_id: str
    dataset_id: str
    registry_tables: tuple[ScopedTableRef, ...]
    registry_views: tuple[ScopedTableRef, ...]
    source_tables: tuple[ScopedTableRef, ...]
    source_ts_id_cols: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        validate_bq_identifier_part(self.project_id, "project_id")
        validate_bq_identifier_part(self.dataset_id, "dataset_id")

    @property
    def all_objects(self) -> tuple[ScopedTableRef, ...]:
        """All scoped registry tables, views, and discovered source tables."""
        return (*self.registry_tables, *self.registry_views, *self.source_tables)

    @property
    def physical_tables(self) -> tuple[ScopedTableRef, ...]:
        """Physical/Iceberg tables eligible for Knowledge Catalog DataProfile scans."""
        return (*self.registry_tables, *self.source_tables)

    def ts_id_col_for(self, source_fqn: str) -> str:
        """Return the resolved ``ts_id_col`` for ``source_fqn``, defaulting to ``ts_id``."""
        for fqn, col_name in self.source_ts_id_cols:
            if fqn == source_fqn:
                return col_name
        return "ts_id"


@dataclass(frozen=True)
class GoldenQuery:
    """One verified natural-language question and BigQuery Standard SQL template."""

    category: str
    question: str
    sql: str


@dataclass(frozen=True)
class BQAgentProbeResult:
    """Structured, non-raising pre-flight status for ``probe_bq_agent_access``."""

    ready: bool
    conversational_api_ready: bool
    knowledge_catalog_ready: bool
    agent_registered: bool
    project_id: str | None = None
    dataset_id: str | None = None
    location: str = "global"
    agent_id: str | None = None
    agent_name: str | None = None
    missing_apis: tuple[str, ...] = ()
    reason: str = ""
    setup_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize probe status to a JSON-compatible dictionary."""
        return {
            "ready": self.ready,
            "conversational_api_ready": self.conversational_api_ready,
            "knowledge_catalog_ready": self.knowledge_catalog_ready,
            "agent_registered": self.agent_registered,
            "project_id": self.project_id,
            "dataset_id": self.dataset_id,
            "location": self.location,
            "agent_id": self.agent_id,
            "agent_name": self.agent_name,
            "missing_apis": list(self.missing_apis),
            "reason": self.reason,
            "setup_hint": self.setup_hint,
        }


@dataclass(frozen=True)
class BQAgentRegistration:
    """Receipt returned by ``ensure_registry_agent``."""

    agent_name: str
    agent_id: str
    project_id: str
    dataset_id: str
    location: str
    created: bool
    scoped_tables: tuple[str, ...]
    scoped_views: tuple[str, ...]
    scoped_sources: tuple[str, ...]
    descriptions_synced: tuple[str, ...] = ()
    glossary_name: str | None = None
    data_scans: tuple[str, ...] = ()

    @property
    def console_url(self) -> str:
        """Direct Google Cloud Console BigQuery Agents Hub URL for this project."""
        query = urlencode({"project": self.project_id})
        return f"https://console.cloud.google.com/bigquery/agents_hub?{query}"

    def console_urls(self, *, region: str = "us-central1") -> Any:
        """Return the full ``ConsoleLinkSet`` for this registered agent."""
        from .console_urls import build_registry_console_urls
        from .rest import resolve_project_number

        return build_registry_console_urls(
            project_id=self.project_id,
            project_number=resolve_project_number(self.project_id),
            dataset_id=self.dataset_id,
            region=region,
            agent_id=self.agent_id,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this registration receipt to a plain dictionary."""
        return {
            "agent_name": self.agent_name,
            "agent_id": self.agent_id,
            "project_id": self.project_id,
            "dataset_id": self.dataset_id,
            "location": self.location,
            "created": self.created,
            "scoped_tables": list(self.scoped_tables),
            "scoped_views": list(self.scoped_views),
            "scoped_sources": list(self.scoped_sources),
            "descriptions_synced": list(self.descriptions_synced),
            "glossary_name": self.glossary_name,
            "data_scans": list(self.data_scans),
            "console_url": self.console_url,
        }


_HTML_TAG_RE = re.compile(r"<[a-zA-Z/!?][^>]*>")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_REF_LINK_DEF_RE = re.compile(r"(?m)^\s*\[[^\]]+\]:\s*\S+.*$")
_UNSAFE_URI_RE = re.compile(r"(?i)\b(?:javascript|vbscript|data):")
_TRUSTED_MD_LINK_PREFIXES: tuple[str, ...] = (
    "https://console.cloud.google.com/",
    "#",
)
_BLOCKED_VEGALITE_KEYS: frozenset[str] = frozenset({"url", "href"})


def _sanitize_markdown_narrative(text: str) -> str:
    """Sanitize LLM-generated narrative before rendering as Jupyter/Colab Markdown."""
    cleaned = _HTML_TAG_RE.sub("", text)
    cleaned = _MD_REF_LINK_DEF_RE.sub("", cleaned)
    cleaned = _MD_IMAGE_RE.sub(
        lambda m: f"(image redacted: {m.group(1)})" if m.group(1).strip() else "(image redacted)",
        cleaned,
    )

    def _replace_link(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2).strip()
        if any(url.startswith(prefix) for prefix in _TRUSTED_MD_LINK_PREFIXES) and not any(
            ch.isspace() for ch in url
        ):
            return match.group(0)
        return label

    cleaned = _MD_LINK_RE.sub(_replace_link, cleaned)
    cleaned = _UNSAFE_URI_RE.sub("blocked:", cleaned)
    if cleaned.count("```") % 2 == 1:
        cleaned = f"{cleaned}\n```"
    return cleaned


def _sanitize_vegalite_spec(spec: Any) -> Any:
    """Recursively strip external ``url`` and ``href`` keys from untrusted Vega-Lite specs."""
    if isinstance(spec, dict):
        return {
            key: _sanitize_vegalite_spec(val)
            for key, val in spec.items()
            if str(key).strip().lower() not in _BLOCKED_VEGALITE_KEYS
        }
    if isinstance(spec, list):
        return [_sanitize_vegalite_spec(item) for item in spec]
    return spec


def _sanitize_inline_markdown_token(text: str) -> str:
    """Strip newlines and backticks from untrusted inline code spans."""
    return text.replace("\r", "").replace("\n", "").replace("`", "'")


def _sanitize_sql_fence_body(sql: str) -> str:
    """Prevent triple-backtick code-fence breakouts inside rendered SQL blocks."""
    return sql.strip().replace("```", "` ` `")


@dataclass(frozen=True)
class BQAgentResponse:
    """Structured answer from a BigQuery Registry ``DataAgent`` or offline router."""

    question: str
    answer: str
    sql: str
    df: pd.DataFrame
    chart_spec: dict[str, Any] | None = None
    conversation_id: str | None = None
    agent_name: str | None = None
    run_id: str | None = None
    mode: Literal["bigquery_agent", "offline"] = "bigquery_agent"
    raw_messages: tuple[dict[str, Any], ...] = field(default=(), repr=False)

    def _repr_markdown_(self) -> str:
        """Render sanitized rich Markdown in Jupyter and Colab notebooks."""
        header = f"### Forecast Registry Agent (`{self.mode}`)"
        if self.run_id:
            header += f" — Run `{_sanitize_inline_markdown_token(self.run_id)}`"
        narrative = (
            _sanitize_markdown_narrative(self.answer)
            if self.answer
            else "*(No narrative text returned.)*"
        )
        parts = [header, "", narrative]
        if self.sql:
            parts.extend(["", "```sql", _sanitize_sql_fence_body(self.sql), "```"])
        if not self.df.empty:
            try:
                raw_preview = self.df.head(10).to_markdown(index=False)
                preview = _sanitize_markdown_narrative(raw_preview) if raw_preview else ""
            except (ImportError, ValueError) as exc:
                logger.debug("Falling back to plain-text table preview: %s", exc)
                preview = (
                    "```text\n"
                    + _sanitize_sql_fence_body(self.df.head(10).to_string(index=False))
                    + "\n```"
                )
            if preview:
                parts.extend(["", preview])
        return "\n".join(parts)

    def plot(
        self,
        *,
        ax: Any = None,
        max_rows: int = 20,
        title: str | None = None,
        render_vegalite: bool = True,
    ) -> Any:
        """Plot this conversational response and return the matplotlib ``Axes``."""
        import pandas as pd

        from ..errors import require_extra

        require_extra("notebook", purpose="Plotting")
        import matplotlib.pyplot as plt

        if render_vegalite and ax is None and isinstance(self.chart_spec, dict):
            try:
                from IPython import get_ipython
                from IPython.display import display

                if get_ipython() is not None:
                    display(
                        {
                            "application/vnd.vegalite.v5+json": _sanitize_vegalite_spec(
                                self.chart_spec
                            ),
                            "text/plain": self.answer or "Forecast Registry Agent chart",
                        },
                        raw=True,
                    )
            except Exception as exc:  # noqa: BLE001 - IPython is optional outside notebooks
                logger.debug("Skipping IPython Vega-Lite display outside notebook: %s", exc)

        frame = self.df
        if (
            frame.empty
            and isinstance(self.chart_spec, dict)
            and isinstance(self.chart_spec.get("data"), dict)
            and isinstance(self.chart_spec["data"].get("values"), list)
        ):
            frame = pd.DataFrame.from_records(
                [row for row in self.chart_spec["data"]["values"] if isinstance(row, dict)]
            )

        created_fig = None
        if ax is None:
            created_fig, ax = plt.subplots(figsize=_PLOT_FIGSIZE)

        try:
            chart_title = title or (
                self.question[:_MAX_PLOT_TITLE_CHARS]
                if self.question
                else "Forecast Registry Agent"
            )
            if frame.empty:
                ax.set_title(f"{chart_title} (no tabular rows)")
                return ax

            head = frame.head(max(1, max_rows)).copy()
            numeric_cols: list[str] = []
            label_cols: list[str] = []
            for col in head.columns:
                non_null_count = int(head[col].notna().sum())
                if non_null_count == 0 or pd.api.types.is_bool_dtype(head[col]):
                    label_cols.append(str(col))
                    continue
                coerced = pd.to_numeric(head[col], errors="coerce")
                # Require every non-null value in the column to parse numerically so
                # mixed string IDs like ["101", "store_a"] stay categorical labels.
                if int(coerced.notna().sum()) == non_null_count:
                    head[col] = coerced
                    numeric_cols.append(str(col))
                else:
                    label_cols.append(str(col))

            if not numeric_cols:
                ax.set_title(f"{chart_title} (no numeric column)")
                return ax

            preferred_y = [col for col in numeric_cols if col.lower() not in _STEP_LIKE_COLUMNS]
            y_col = preferred_y[0] if preferred_y else numeric_cols[0]
            x_step_candidates = [
                col
                for col in head.columns
                if str(col).lower() in _STEP_AXIS_COLUMNS and str(col) != y_col
            ]

            if x_step_candidates:
                x_col = str(x_step_candidates[0])
                ax.plot(
                    head[x_col],
                    head[y_col],
                    marker="o",
                    linewidth=2.0,
                    color=_PLOT_PRIMARY_COLOR,
                )
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                ax.grid(True, alpha=0.25)
            else:
                lbl_col = label_cols[0] if label_cols else None
                labels = (
                    [str(val) for val in head[lbl_col]]
                    if lbl_col is not None
                    else [str(idx) for idx in head.index]
                )
                positions = list(range(len(head)))
                ax.barh(positions, head[y_col].fillna(0.0), color=_PLOT_PRIMARY_COLOR, alpha=0.88)
                ax.set_yticks(positions)
                ax.set_yticklabels(labels)
                ax.invert_yaxis()
                ax.set_xlabel(y_col)
                ax.grid(True, axis="x", alpha=0.25)

            ax.set_title(chart_title)
            return ax
        except Exception:
            if created_fig is not None:
                plt.close(created_fig)
            raise

    def to_dict(self) -> dict[str, Any]:
        """Serialize this response into an RFC 8259 strict JSON-compatible dictionary."""
        raw_rows = self.df.head(_MAX_RESPONSE_PREVIEW_ROWS).to_dict(orient="records")
        return {
            "question": self.question,
            "answer": self.answer,
            "sql": self.sql,
            "rows": sanitize_json_value(raw_rows),
            "row_count": len(self.df),
            "has_chart_spec": self.chart_spec is not None,
            "conversation_id": self.conversation_id,
            "agent_name": self.agent_name,
            "run_id": self.run_id,
            "mode": self.mode,
        }
