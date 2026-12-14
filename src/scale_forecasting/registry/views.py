"""Curated BigQuery analytical SQL views over the forecast registry."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from .ids import REPAIR_SUFFIX
from .metadata import column_description, object_description, sql_escape_description
from .views_core import CORE_VIEW_BODIES
from .views_diagnostics import (
    DIAGNOSTIC_VIEW_BODIES,
)
from .views_diagnostics import (
    RECONCILED_SUFFIX_REGEX as _RECONCILED_SUFFIX_REGEX,
)

_VIEW_BODIES: Mapping[str, str] = MappingProxyType({**CORE_VIEW_BODIES, **DIAGNOSTIC_VIEW_BODIES})

CORE_VIEW_NAMES: tuple[str, ...] = (
    "v_run_summary",
    "v_run_jobs",
    "v_model_leaderboard",
    "v_backtest_coverage",
    "v_model_leaderboard_comparable",
)
DIAGNOSTIC_VIEW_NAMES: tuple[str, ...] = (
    "v_fva_waterfall",
    "v_horizon_decay",
    "v_bias_and_exceptions",
    "v_anomalies",
    "v_feature_attributions",
    "v_executive_sop_summary",
)
VIEW_NAMES: tuple[str, ...] = tuple(_VIEW_BODIES)


def _split_top_level_commas(select_list: str) -> list[str]:
    """Split a SQL SELECT list on top-level commas, ignoring commas inside parentheses/quotes."""
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote = False
    i = 0
    while i < len(select_list):
        ch = select_list[i]
        if ch == "'" and (i == 0 or select_list[i - 1] != "\\"):
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")" and depth > 0:
                depth -= 1
            elif ch == "," and depth == 0:
                items.append("".join(buf).strip())
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def view_output_columns(view_name: str) -> list[str]:
    """Return the ordered list of output column names produced by ``view_name``'s final SELECT."""
    body = _VIEW_BODIES[view_name]
    select_list = body.rsplit("\nSELECT\n", 1)[1].split("\nFROM ", 1)[0]
    cols: list[str] = []
    for expr in _split_top_level_commas(select_list):
        normalized = " ".join(expr.split())
        if " AS " in normalized:
            col = normalized.rsplit(" AS ", 1)[1]
        else:
            col = normalized.rsplit(".", 1)[-1]
        cols.append(col)
    return cols


def _annotated_view_header(dataset: str, view_name: str) -> str:
    """Render the ``CREATE OR REPLACE VIEW ... (...) OPTIONS (...) AS`` header for ``view_name``."""
    cols = view_output_columns(view_name)
    col_lines = []
    for idx, col in enumerate(cols):
        col_desc = sql_escape_description(column_description(view_name, col))
        comma = "," if idx < len(cols) - 1 else ""
        col_lines.append(f"  {col} OPTIONS(description='{col_desc}'){comma}")
    view_desc = sql_escape_description(object_description(view_name))
    return (
        f"CREATE OR REPLACE VIEW `{dataset}.{view_name}` (\n"
        + "\n".join(col_lines)
        + "\n)\nOPTIONS (\n"
        + f"  description = '{view_desc}'\n"
        + ") AS"
    )


def render_create_views(dataset: str) -> dict[str, str]:
    """Render ``{view_name: CREATE OR REPLACE VIEW statement}`` for all 11 analyst views.

    Args:
        dataset: dataset ref, ``project.dataset`` or ``dataset`` — substituted for both the view
            name and the registry tables it reads.

    Each statement is ``CREATE OR REPLACE`` (idempotent — safe to re-run on every ``ensure``) and
    carries positional column ``OPTIONS(description='...')`` and view ``OPTIONS(description='...')``
    derived from `registry.metadata`.
    """
    out: dict[str, str] = {}
    for name, body in _VIEW_BODIES.items():
        raw_prefix = f"CREATE OR REPLACE VIEW `{{d}}.{name}` AS"
        if not (body.startswith(raw_prefix)):
            raise ValueError(f"{name} missing standard view header")
        rest = (
            body[len(raw_prefix) :]
            .replace("{d}", dataset)
            .replace("{repair_suffix}", REPAIR_SUFFIX)
            .replace("{reconciled_suffix_regex}", _RECONCILED_SUFFIX_REGEX)
        )
        out[name] = f"{_annotated_view_header(dataset, name)}{rest};"
    return out
