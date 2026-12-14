"""BigQuery SQL cadence/model maps, identifier validation, and cutoff helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from ...errors import ConfigError

if TYPE_CHECKING:
    from ...config_schema import RunConfig

_BQ_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,299}$")


def quote_sql_string(value: str) -> str:
    """Escape backslashes and single quotes for BigQuery SQL string literals (P0-1)."""
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def validate_bq_ident(name: str) -> str:
    """Validate a BigQuery column identifier against injection characters."""
    if not isinstance(name, str) or not _BQ_IDENT_RE.fullmatch(name):
        raise ConfigError(f"Invalid BigQuery column identifier: {name!r}")
    return name


def quote_bq_ident(name: str) -> str:
    return f"`{validate_bq_ident(name)}`"


_CONFIDENCE_LEVEL = 0.8

# Symmetric one-step window around each custom holiday (BQML defaults; small + generic).
_PREHOLIDAY_DAYS = 1
_POSTHOLIDAY_DAYS = 1

# BQML model_type per native model name. TimesFM has no CREATE MODEL (AI.FORECAST is serverless).
_MODEL_TYPE: Mapping[str, str] = MappingProxyType(
    {
        "arima_plus": "ARIMA_PLUS",
    }
)

# pandas offset alias → (BQML data_frequency, DATE_SUB INTERVAL unit). Covers the common cadences;
# anything else falls back to daily, which is the shipped generator's cadence.
_FREQ_MAP: Mapping[str, tuple[str, str]] = MappingProxyType(
    {
        "D": ("DAILY", "DAY"),
        "W": ("WEEKLY", "WEEK"),
        "M": ("MONTHLY", "MONTH"),
        "MS": ("MONTHLY", "MONTH"),
        "H": ("HOURLY", "HOUR"),
        "Q": ("QUARTERLY", "QUARTER"),
        "Y": ("YEARLY", "YEAR"),
        "A": ("YEARLY", "YEAR"),
    }
)


def _freq(cfg: RunConfig) -> tuple[str, str]:
    """Return ``(data_frequency, interval_unit)`` for the run's cadence (defaults to daily)."""
    return _FREQ_MAP.get(cfg.data.freq.upper(), ("DAILY", "DAY"))


def snapshot_clause(snapshot_millis: int | None) -> str:
    """The ``FOR SYSTEM_TIME AS OF`` clause pinning a source read to the run's snapshot (else "").

    Appended immediately *after* each backtick-quoted source-table reference so every native SQL
    statement time-travels to the identical instant every other job in the run reads — the same
    snapshot the Spark and Ray readers pin to (`registry.header.snapshot_millis_for`). ``None``
    renders nothing, so an un-pinned run's SQL is byte-identical to the pre-snapshot behavior (and
    only the source tables carry it — model objects and the registry tables are never
    time-travelled).
    """
    if snapshot_millis is None:
        return ""
    return f" FOR SYSTEM_TIME AS OF TIMESTAMP_MILLIS({snapshot_millis})"


_snapshot_clause = snapshot_clause


def _quote_ident_expr(expr: str) -> str:
    """Quote a bare or ``alias.col`` SQL column expression safely with backticks."""
    if "`" in expr:
        return expr
    if "." in expr:
        alias, col = expr.split(".", 1)
        return f"{validate_bq_ident(alias)}.{quote_bq_ident(col)}"
    return quote_bq_ident(expr)


def series_filter(
    cfg: RunConfig, source: str, id_expr: str, *, snapshot_millis: int | None = None
) -> str:
    """A ``ts_id IN (...)`` fragment for the deterministic ``series_limit`` subset (``""`` if none).

    Same rule as ``spark_io._limit_series``: distinct ids → ordered → first N. ``id_expr`` is the
    column reference to constrain (bare ``ts_id`` in a scan, ``s.ts_id`` under a join alias). The
    subquery reads the source, so it carries the run's snapshot pin too (`_snapshot_clause`).
    """
    limit = cfg.data.series_limit
    if limit is None:
        return ""
    q_idc = quote_bq_ident(cfg.data.ts_id_col)
    q_id_expr = _quote_ident_expr(id_expr)
    snap = _snapshot_clause(snapshot_millis)
    return (
        f"{q_id_expr} IN (SELECT {q_idc} FROM `{source}`{snap} "
        f"GROUP BY {q_idc} ORDER BY {q_idc} LIMIT {limit})"
    )


_series_filter = series_filter


def _cutoff_expr(
    cfg: RunConfig, source: str, back_steps: int, *, snapshot_millis: int | None = None
) -> str:
    """Scalar subquery for a training cutoff date: ``MAX(ds) - back_steps`` over the source.

    ``back_steps`` is the number of cadence units to step back from the last observed date, so the
    model trains on ``ds <= cutoff`` and is scored on the ``horizon`` window after it. A single
    global cutoff (not per-series) keeps every series' fold window aligned — the shipped data shares
    one date span, so this is exact; note it if your series end on different dates.
    """
    _, unit = _freq(cfg)
    q_datec = quote_bq_ident(cfg.data.date_col)
    snap = _snapshot_clause(snapshot_millis)
    if unit == "HOUR":
        return (
            f"(SELECT TIMESTAMP_SUB(TIMESTAMP(MAX({q_datec})), "
            f"INTERVAL {back_steps} HOUR) FROM `{source}`{snap})"
        )
    return f"(SELECT DATE_SUB(MAX({q_datec}), INTERVAL {back_steps} {unit}) FROM `{source}`{snap})"


def fold_plan(cfg: RunConfig) -> list[tuple[int, int]]:
    """The backtest folds as ``[(fold_id, back_steps)]`` — pure, mirrors ``backtest.make_folds``.

    ``make_folds`` anchors folds from the end: fold ``k``'s validation window starts at position
    ``n - horizon - (n_folds - 1 - k) * step``, and training stops ``gap`` observations before that.
    In date space anchored on ``MAX(ds)`` that makes the last *training* date
    ``MAX(ds) - back_steps`` where ``back_steps = horizon + gap + (n_folds-1-k)*step`` — independent
    of each series' length, so this is a pure function of ``cfg.backtest``. The embargo enters here
    and nowhere else in the fold arithmetic, which is what keeps the two engines from disagreeing
    about it: everything downstream reads ``back_steps``.
    ``fold_id`` ordering matches ``make_folds`` (fold 0 is the
    earliest / largest step-back), so native and Python OOF fold ids line up. The per-series
    min-train feasibility guard ``make_folds`` enforces is *not* replicated in SQL (BQML trains on
    whatever history precedes the cutoff); series too short for a fold simply train on less.

    The **last** entry is therefore the smallest step-back — `backtest.holdout_fold_id` — and the
    role is left implicit here rather than carried in the tuple: this function's whole contract is
    that its numbering matches ``make_folds``, so restating the derived value would give the two
    engines two places to disagree. ``test_bigquery_sql`` asserts the identity instead.
    """
    bt = cfg.backtest
    return [(k, bt.horizon + bt.gap + (bt.n_folds - 1 - k) * bt.step) for k in range(bt.n_folds)]


CONFIDENCE_LEVEL = _CONFIDENCE_LEVEL
PREHOLIDAY_DAYS = _PREHOLIDAY_DAYS
POSTHOLIDAY_DAYS = _POSTHOLIDAY_DAYS
MODEL_TYPE = _MODEL_TYPE
FREQ_MAP = _FREQ_MAP
freq_for = _freq
cutoff_expr = _cutoff_expr
