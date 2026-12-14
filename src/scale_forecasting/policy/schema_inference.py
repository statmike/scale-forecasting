"""Panel schema inference (ts_id, date, target, frequency) for DataFrames and BigQuery."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataError, get_logger

_log = get_logger(__name__)


_TS_ID_CANDIDATES: tuple[str, ...] = (
    "ts_id",
    "series_id",
    "unique_id",
    "id",
    "item_id",
    "sku",
    "store_id",
    "entity_id",
)
_DATE_CANDIDATES: tuple[str, ...] = (
    "ds",
    "date",
    "timestamp",
    "datetime",
    "time",
    "week",
    "month",
    "period",
)
_TARGET_CANDIDATES: tuple[str, ...] = (
    "y",
    "target",
    "value",
    "sales",
    "demand",
    "revenue",
    "qty",
    "quantity",
    "count",
    "ot",
)
_BQ_TEMPORAL_TYPES: frozenset[str] = frozenset({"DATE", "DATETIME", "TIMESTAMP"})
_BQ_NUMERIC_TYPES: frozenset[str] = frozenset(
    {"FLOAT", "FLOAT64", "NUMERIC", "BIGNUMERIC", "INT64", "INTEGER"}
)


def _is_temporal_column(s: pd.Series) -> bool:
    """Return True if Series ``s`` holds calendar dates or timestamps (never raw floats/bools)."""
    if pd.api.types.is_datetime64_any_dtype(s) or isinstance(s.dtype, pd.PeriodDtype):
        return True
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_float_dtype(s):
        return False
    non_null = s.dropna().head(50)
    if non_null.empty:
        return False
    if pd.api.types.is_integer_dtype(s):
        vals = pd.to_numeric(non_null, errors="coerce")
        med = float(vals.median()) if not vals.empty else 0.0
        # Only accept YYYYMMDD integer dates (e.g. 20240101), never small integer IDs/counts.
        return 19000101.0 <= med <= 21001231.0
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(non_null, errors="coerce")
    return bool(parsed.notna().mean() >= 0.8)


def _is_numeric_target_column(s: pd.Series) -> bool:
    """Return True if Series ``s`` holds numeric observations suitable for a forecast target."""
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return False
    non_null = s.dropna().head(50)
    if non_null.empty:
        return False
    if pd.api.types.is_numeric_dtype(s):
        return True
    parsed = pd.to_numeric(non_null, errors="coerce")
    return bool(parsed.notna().mean() >= 0.8)


def _resolve_bq_table_columns(
    client: Any,
    fq_table: str,
    *,
    ts_id_col: str | None = None,
    date_col: str | None = None,
    target_col: str | None = None,
) -> tuple[str, str, str | None]:
    """Inspect BigQuery table schema metadata (0 bytes scanned) to resolve column roles safely."""
    try:
        table_obj = client.get_table(fq_table)
        schema = list(getattr(table_obj, "schema", None) or [])
    except Exception as _exc:  # noqa: BLE001 - mock clients or restricted metadata fall back to sample
        _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
        schema = []
    if not schema:
        return ts_id_col or "ts_id", date_col or "ds", target_col

    col_types: dict[str, str] = {
        str(f.name): str(getattr(f, "field_type", "")).upper() for f in schema
    }
    cols = list(col_types.keys())
    lower_to_actual = {c.lower(): c for c in cols}

    # 1. Resolve date_col from BigQuery schema
    if date_col is not None:
        if date_col not in col_types:
            raise DataError(
                f"date_col='{date_col}' not found in BigQuery table '{fq_table}' columns {cols}."
            )
        if col_types[date_col] in _BQ_NUMERIC_TYPES or col_types[date_col] == "BOOL":
            raise DataError(
                f"date_col='{date_col}' in '{fq_table}' has non-temporal BigQuery type "
                f"'{col_types[date_col]}'."
            )
        eff_date = date_col
    else:
        eff_date = next(
            (
                lower_to_actual[c]
                for c in _DATE_CANDIDATES
                if c in lower_to_actual
                and (
                    col_types[lower_to_actual[c]] in _BQ_TEMPORAL_TYPES
                    or col_types[lower_to_actual[c]] == "STRING"
                )
            ),
            "",
        )
        if not eff_date:
            temporal_cols = [c for c, t in col_types.items() if t in _BQ_TEMPORAL_TYPES]
            if len(temporal_cols) == 1:
                eff_date = temporal_cols[0]
            else:
                raise DataError(
                    f"Could not unambiguously infer date_col for BigQuery table '{fq_table}' "
                    f"(temporal columns={temporal_cols}, all columns={cols}). "
                    "Pass date_col='<column_name>' explicitly."
                )

    # 2. Resolve ts_id_col from BigQuery schema
    if ts_id_col is not None:
        if ts_id_col not in col_types:
            raise DataError(
                f"ts_id_col='{ts_id_col}' not found in BigQuery table '{fq_table}' columns {cols}."
            )
        eff_ts = ts_id_col
    else:
        eff_ts = next(
            (
                lower_to_actual[c]
                for c in _TS_ID_CANDIDATES
                if c in lower_to_actual and lower_to_actual[c] != eff_date
            ),
            "",
        )
        if not eff_ts:
            id_cols = [
                c
                for c, t in col_types.items()
                if c != eff_date and t in ("STRING", "INT64", "INTEGER", "BYTES")
            ]
            if len(id_cols) == 1:
                eff_ts = id_cols[0]
            else:
                raise DataError(
                    f"Could not unambiguously infer ts_id_col for BigQuery table '{fq_table}' "
                    f"(identifier candidates={id_cols}, all columns={cols}). "
                    "Pass ts_id_col='<column_name>' explicitly."
                )

    # 3. Resolve target_col from BigQuery schema (if possible)
    eff_target: str | None = target_col
    if eff_target is not None:
        if eff_target not in col_types:
            raise DataError(
                f"target_col='{eff_target}' not found in BigQuery table '{fq_table}' "
                f"columns {cols}."
            )
        if col_types[eff_target] not in _BQ_NUMERIC_TYPES:
            raise DataError(
                f"target_col='{eff_target}' in '{fq_table}' has non-numeric BigQuery type "
                f"'{col_types[eff_target]}'."
            )
    else:
        eff_target = next(
            (
                lower_to_actual[c]
                for c in _TARGET_CANDIDATES
                if c in lower_to_actual
                and lower_to_actual[c] not in (eff_ts, eff_date)
                and col_types[lower_to_actual[c]] in _BQ_NUMERIC_TYPES
            ),
            None,
        )
        if eff_target is None:
            num_cols = [
                c
                for c, t in col_types.items()
                if c not in (eff_ts, eff_date) and t in _BQ_NUMERIC_TYPES
            ]
            if len(num_cols) == 1:
                eff_target = num_cols[0]
    return eff_ts, eff_date, eff_target


def _infer_columns_and_freq(
    df: pd.DataFrame,
    *,
    ts_id_col: str | None = None,
    date_col: str | None = None,
    target_col: str | None = None,
    freq: str | None = None,
) -> tuple[str, str, str, str]:
    """Deterministically detect and dtype-verify ``(ts_id_col, date_col, target_col, freq)``."""
    if df.empty:
        raise DataError("Cannot inspect an empty DataFrame for auto-forecasting.")

    cols = list(df.columns)
    lower_to_actual = {str(c).lower(): str(c) for c in cols}

    # 1. Resolve and verify date_col
    if date_col is not None:
        if date_col not in df.columns:
            raise DataError(f"Column '{date_col}' not found in DataFrame columns {cols}.")
        if not _is_temporal_column(df[date_col]):
            raise DataError(
                f"Column date_col='{date_col}' (dtype={df[date_col].dtype}) does not contain "
                "valid dates or timestamps."
            )
        eff_date = date_col
    else:
        eff_date = next(
            (
                lower_to_actual[c]
                for c in _DATE_CANDIDATES
                if c in lower_to_actual and _is_temporal_column(df[lower_to_actual[c]])
            ),
            "",
        )
        if not eff_date:
            temporal_cols = [c for c in cols if _is_temporal_column(df[c])]
            if len(temporal_cols) == 1:
                eff_date = str(temporal_cols[0])
            else:
                raise DataError(
                    f"Could not unambiguously infer date_col from columns {cols} "
                    f"(temporal candidates={temporal_cols}). "
                    "Pass date_col='<column_name>' explicitly."
                )

    # 2. Resolve and verify ts_id_col
    if ts_id_col is not None:
        if ts_id_col not in df.columns:
            raise DataError(f"Column '{ts_id_col}' not found in DataFrame columns {cols}.")
        eff_ts = ts_id_col
    else:
        eff_ts = next(
            (
                lower_to_actual[c]
                for c in _TS_ID_CANDIDATES
                if c in lower_to_actual and lower_to_actual[c] != eff_date
            ),
            "",
        )
        if not eff_ts:
            id_candidates = [
                str(c)
                for c in cols
                if str(c) != eff_date
                and not pd.api.types.is_float_dtype(df[c])
                and not pd.api.types.is_bool_dtype(df[c])
                and not pd.api.types.is_datetime64_any_dtype(df[c])
            ]
            if len(id_candidates) == 1:
                eff_ts = id_candidates[0]
            else:
                raise DataError(
                    f"Could not unambiguously infer ts_id_col from columns {cols} "
                    f"(identifier candidates={id_candidates}). "
                    "Pass ts_id_col='<column_name>' explicitly."
                )

    # 3. Resolve and verify target_col
    if target_col is not None:
        if target_col not in df.columns:
            raise DataError(f"Column '{target_col}' not found in DataFrame columns {cols}.")
        if not _is_numeric_target_column(df[target_col]):
            raise DataError(
                f"Column target_col='{target_col}' (dtype={df[target_col].dtype}) is not numeric."
            )
        eff_target = target_col
    else:
        eff_target = next(
            (
                lower_to_actual[c]
                for c in _TARGET_CANDIDATES
                if c in lower_to_actual
                and lower_to_actual[c] not in (eff_ts, eff_date)
                and _is_numeric_target_column(df[lower_to_actual[c]])
            ),
            "",
        )
        if not eff_target:
            num_candidates = [
                str(c)
                for c in cols
                if str(c) not in (eff_ts, eff_date) and _is_numeric_target_column(df[c])
            ]
            if len(num_candidates) == 1:
                eff_target = num_candidates[0]
            else:
                raise DataError(
                    f"Could not unambiguously infer target_col from columns {cols} "
                    f"(numeric candidates={num_candidates}). "
                    "Pass target_col='<column_name>' explicitly."
                )

    if freq is not None:
        return eff_ts, eff_date, eff_target, freq

    # Infer frequency from the longest series so a short cold-start first series cannot skew it.
    counts = df[eff_ts].value_counts(dropna=True)
    rep_ts = counts.index[0] if not counts.empty else df[eff_ts].iloc[0]
    sample_dates = (
        pd.to_datetime(df.loc[df[eff_ts] == rep_ts, eff_date], errors="coerce")
        .dropna()
        .sort_values()
        .unique()
    )
    if len(sample_dates) >= 3:
        inferred = pd.infer_freq(pd.DatetimeIndex(sample_dates))
        if inferred:
            if inferred.startswith("W"):
                return eff_ts, eff_date, eff_target, "W"
            if inferred in ("MS", "ME", "M"):
                return eff_ts, eff_date, eff_target, "MS" if inferred == "MS" else "ME"
            if inferred.startswith(("QS", "QE", "Q")):
                return eff_ts, eff_date, eff_target, "QS" if inferred.startswith("QS") else "QE"
            if inferred.startswith(("YS", "YE", "AS", "AE", "Y", "A")):
                return eff_ts, eff_date, eff_target, "YS"
            if inferred in ("D", "B", "h", "H"):
                return eff_ts, eff_date, eff_target, "h" if inferred in ("h", "H") else "D"
        dt_arr = pd.DatetimeIndex(sample_dates).to_numpy(dtype="datetime64[s]")
        diff_s = np.diff(dt_arr).astype(np.float64)
        med_days = float(np.median(diff_s)) / 86400.0
        if 0.03 <= med_days <= 0.06:
            return eff_ts, eff_date, eff_target, "h"
        if 6.5 <= med_days <= 7.5:
            return eff_ts, eff_date, eff_target, "W"
        if 27.0 <= med_days <= 32.0:
            return eff_ts, eff_date, eff_target, "MS"
        if 85.0 <= med_days <= 95.0:
            return eff_ts, eff_date, eff_target, "QS"
        if 355.0 <= med_days <= 375.0:
            return eff_ts, eff_date, eff_target, "YS"
    return eff_ts, eff_date, eff_target, "D"


resolve_bq_table_columns = _resolve_bq_table_columns
infer_columns_and_freq = _infer_columns_and_freq
