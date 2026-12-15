"""Predictions, out-of-fold, source history, covariates, and attribution BigQuery readers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .tables import bigquery_client, resolve_settings
from .time_parse import parse_ts as parse_ts

if TYPE_CHECKING:
    from ..settings import Settings

import re

from ..errors import get_logger
from .run_reads import read_run_config

_log = get_logger(__name__)


def read_predictions(
    run_id: str,
    *,
    ts_ids: list[str] | None = None,
    models: list[str] | None = None,
    limit: int | None = 10000,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O
    """Return deduped ``forecast_predictions`` rows for ``run_id``, optionally filtered by series
    and model.

    Deduplicates with the same ``QUALIFY ROW_NUMBER()`` rule as the serving views (latest write
    wins per ``(run_id, ts_id, model_type, ensemble_id, forecast_date)``) and orders by
    ``ts_id, model_type, forecast_date``. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    clauses = ["run_id=@run_id"]
    params: list[Any] = [bigquery.ScalarQueryParameter("run_id", "STRING", run_id)]
    if ts_ids is not None:
        if not ts_ids:
            return []
        clauses.append("ts_id IN UNNEST(@ts_ids)")
        params.append(bigquery.ArrayQueryParameter("ts_ids", "STRING", list(ts_ids)))
    if models is not None:
        if not models:
            return []
        clauses.append("model_type IN UNNEST(@models)")
        params.append(bigquery.ArrayQueryParameter("models", "STRING", list(models)))
    limit_sql = ""
    if limit is not None:
        params.append(bigquery.ScalarQueryParameter("limit", "INT64", limit))
        limit_sql = " LIMIT @limit"
    where_sql = " AND ".join(clauses)
    sql = (
        "SELECT ts_id, model_type, ensemble_id, compute_engine, forecast_date, "
        "yhat, yhat_lower, yhat_upper, TO_JSON_STRING(explanations) AS explanations "
        f"FROM `{resolved.registry_table_ref('forecast_predictions')}` "
        f"WHERE {where_sql} "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, ensemble_id, forecast_date "
        "ORDER BY created_at DESC NULLS LAST) = 1 "
        f"ORDER BY ts_id, model_type, forecast_date{limit_sql}"
    )
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_predictions failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_oof(
    run_id: str,
    *,
    ts_ids: list[str] | None = None,
    models: list[str] | None = None,
    limit: int | None = 10000,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O
    """Return deduped ``backtest_oof`` rows for ``run_id``, optionally filtered by series and model.

    Deduplicates per ``(run_id, ts_id, model_type, ensemble_id, fold_id, forecast_date)`` and
    orders by ``ts_id, model_type, fold_id, forecast_date``. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    clauses = ["run_id=@run_id"]
    params: list[Any] = [bigquery.ScalarQueryParameter("run_id", "STRING", run_id)]
    if ts_ids is not None:
        if not ts_ids:
            return []
        clauses.append("ts_id IN UNNEST(@ts_ids)")
        params.append(bigquery.ArrayQueryParameter("ts_ids", "STRING", list(ts_ids)))
    if models is not None:
        if not models:
            return []
        clauses.append("model_type IN UNNEST(@models)")
        params.append(bigquery.ArrayQueryParameter("models", "STRING", list(models)))
    limit_sql = ""
    if limit is not None:
        params.append(bigquery.ScalarQueryParameter("limit", "INT64", limit))
        limit_sql = " LIMIT @limit"
    where_sql = " AND ".join(clauses)
    sql = (
        "SELECT ts_id, model_type, ensemble_id, fold_id, cutoff_date, forecast_date, "
        "horizon_step, y_true, yhat, yhat_lower, yhat_upper "
        f"FROM `{resolved.registry_table_ref('backtest_oof')}` "
        f"WHERE {where_sql} "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, ensemble_id, fold_id, forecast_date "
        "ORDER BY created_at DESC NULLS LAST) = 1 "
        f"ORDER BY ts_id, model_type, fold_id, forecast_date{limit_sql}"
    )
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_oof failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_series_history(
    run_id: str,
    *,
    ts_ids: list[str] | None = None,
    history_tail: int = 120,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O
    """Read the last ``history_tail`` historical observations per series for ``run_id``'s source
    panel.

    Uses the run's stored `RunConfig` (`read_run_config`) to locate the source table and column
    mappings (and builds hierarchical aggregate series when ``hierarchy.enabled=True``). Returns
    ``[]`` if the run has no stored config. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..config import RunConfig
    from ..engines.bigquery_sql import build_history_query
    from ..errors import RegistryError

    raw = read_run_config(run_id, settings=settings)
    if not raw:
        return []
    try:
        cfg = RunConfig.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - legacy past run config fallback
        _log.debug("Legacy RunConfig fallback in read_series_history(%s): %s", run_id, exc)
        data_blk = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        if not data_blk or "source_table" not in data_blk:
            return []
        cfg = RunConfig.model_validate(
            {
                "run_name": str(raw.get("run_name") or "past-run"),
                "data": {
                    k: v
                    for k, v in data_blk.items()
                    if k
                    in (
                        "source_table",
                        "ts_id_col",
                        "date_col",
                        "target_col",
                        "freq",
                        "horizon",
                        "series_limit",
                    )
                },
                "models": ["naive_seasonal"],
            }
        )
    if ts_ids is not None and not ts_ids:
        return []
    resolved = resolve_settings(settings)
    from .header import snapshot_millis_for

    try:
        snapshot_millis = snapshot_millis_for(run_id, settings=resolved)
    except Exception as _snap_exc:  # noqa: BLE001 - best-effort snapshot lookup
        _log.debug("snapshot_millis_for(%s) unavailable: %s", run_id, _snap_exc)
        snapshot_millis = None
    base_sql = (
        build_history_query(cfg, resolved.dataset_ref, snapshot_millis=snapshot_millis)
        .rstrip()
        .rstrip(";")
    )
    if cfg.hierarchy.enabled:
        client = bigquery_client(resolved.project_id)
        try:
            df = client.query(base_sql).result().to_dataframe()
        except Exception as exc:  # re-raised with context
            raise RegistryError(f"read_series_history failed for run {run_id}: {exc}") from exc
        if df.empty:
            return []
        hier_cols = {col for level in cfg.hierarchy.levels for col in level}
        if hier_cols and hier_cols.issubset(df.columns):
            from ..reconciliation import build_hierarchy

            hist_cfg = cfg.model_copy(
                update={
                    "data": cfg.data.model_copy(
                        update={"ts_id_col": "ts_id", "date_col": "ds", "target_col": "y"}
                    )
                }
            )
            df, _ = build_hierarchy(df, hist_cfg)
        if ts_ids:
            df = df[df["ts_id"].astype(str).isin(set(ts_ids))]
        if history_tail > 0:
            df = df.sort_values(["ts_id", "ds"]).groupby("ts_id", as_index=False).tail(history_tail)
        return [
            {"ts_id": str(rec["ts_id"]), "ds": rec["ds"], "y": float(rec["y"])}
            for rec in df[["ts_id", "ds", "y"]].to_dict(orient="records")
        ]

    params: list[Any] = [bigquery.ScalarQueryParameter("tail", "INT64", max(1, history_tail))]
    ts_clause = ""
    if ts_ids:
        ts_clause = " WHERE ts_id IN UNNEST(@ts_ids)"
        params.append(bigquery.ArrayQueryParameter("ts_ids", "STRING", list(ts_ids)))
    sql = (
        f"WITH hist AS ({base_sql}) "
        f"SELECT ts_id, ds, y FROM hist{ts_clause} "
        "QUALIFY ROW_NUMBER() OVER (PARTITION BY ts_id ORDER BY ds DESC) <= @tail "
        "ORDER BY ts_id, ds"
    )
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_series_history failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_series_covariates(
    run_id: str,
    *,
    ts_id: str,
    history_tail: int = 120,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O
    """Read the last ``history_tail`` rows of configured dynamic covariates for ``ts_id`` on
    ``run_id`` (plus future covariates from ``synthetic_future_covariates`` when available).

    Returns ``[]`` if the run has no stored config or no configured dynamic covariates.
    """
    from google.cloud import bigquery

    from ..config import RunConfig
    from ..engines.bigquery_names import source_ref
    from ..errors import RegistryError

    raw = read_run_config(run_id, settings=settings)
    if not raw:
        return []
    try:
        cfg = RunConfig.model_validate(raw)
    except Exception as exc:  # noqa: BLE001 - legacy past run config fallback
        _log.debug("Legacy RunConfig fallback in read_series_covariates(%s): %s", run_id, exc)
        data_blk = raw.get("data") if isinstance(raw.get("data"), dict) else {}
        if not data_blk or "source_table" not in data_blk:
            return []
        cfg = RunConfig.model_validate(
            {
                "run_name": str(raw.get("run_name") or "past-run"),
                "data": {
                    k: v
                    for k, v in data_blk.items()
                    if k
                    in (
                        "source_table",
                        "ts_id_col",
                        "date_col",
                        "target_col",
                        "freq",
                        "horizon",
                        "series_limit",
                    )
                },
                "models": ["naive_seasonal"],
            }
        )
    cov_cols = cfg.features.dynamic_covariates
    if not cov_cols or cfg.hierarchy.enabled:
        return []

    _bq_col_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,299}$")

    def _quote_col(col_name: str) -> str:
        if not isinstance(col_name, str) or not _bq_col_re.fullmatch(col_name):
            raise ValueError(f"Invalid BigQuery column identifier: {col_name!r}")
        return f"`{col_name}`"

    resolved = resolve_settings(settings)
    source = source_ref(cfg, resolved.dataset_ref)
    idc = _quote_col(cfg.data.ts_id_col)
    datec = _quote_col(cfg.data.date_col)
    quoted_covs = [_quote_col(c) for c in cov_cols]
    col_sql = ", ".join([f"{idc} AS ts_id", f"{datec} AS ds", *quoted_covs])
    sql = (
        f"SELECT {col_sql} FROM `{source}` "
        f"WHERE {idc}=@ts_id "
        f"QUALIFY ROW_NUMBER() OVER (PARTITION BY {idc} ORDER BY {datec} DESC) <= @tail "
        f"ORDER BY {datec}"
    )
    params: list[Any] = [
        bigquery.ScalarQueryParameter("ts_id", "STRING", ts_id),
        bigquery.ScalarQueryParameter("tail", "INT64", max(1, history_tail)),
    ]
    client = bigquery_client(resolved.project_id)
    try:
        rows = [
            dict(r)
            for r in client.query(
                sql, job_config=bigquery.QueryJobConfig(query_parameters=params)
            ).result()
        ]
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_series_covariates failed for run {run_id}: {exc}") from exc

    # When known_future_covariates are configured on the shipped synthetic panel, also fetch
    # future horizon rows from synthetic_future_covariates if present.
    future_cols = cfg.features.known_future_covariates
    if future_cols and cfg.data.source_table.endswith("synthetic_daily_series"):
        fut_table = f"{resolved.dataset_ref}.synthetic_future_covariates"
        fut_col_sql = ", ".join(["`ts_id`", "`ds`", *(_quote_col(c) for c in future_cols)])
        fut_sql = (
            f"SELECT {fut_col_sql} FROM `{fut_table}` WHERE ts_id=@ts_id ORDER BY ds LIMIT @horizon"
        )
        fut_params = [
            bigquery.ScalarQueryParameter("ts_id", "STRING", ts_id),
            bigquery.ScalarQueryParameter("horizon", "INT64", cfg.data.horizon),
        ]
        try:
            fut_rows = [
                dict(r)
                for r in client.query(
                    fut_sql, job_config=bigquery.QueryJobConfig(query_parameters=fut_params)
                ).result()
            ]
            rows.extend(fut_rows)
        except Exception as exc:  # noqa: BLE001 - optional future table
            import logging

            logging.getLogger(__name__).debug(
                "Optional synthetic_future_covariates query skipped: %s", exc
            )
    return rows


def read_feature_attributions(
    run_id: str,
    *,
    ts_ids: list[str] | None = None,
    models: list[str] | None = None,
    level: str = "global",
    limit: int = 5000,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O
    """Read Tier 1 (``level="global"``) or Tier 2 (``level="local"``) feature attributions.

    - ``level="global"`` queries deduped full-fit ``forecast_metadata`` rows carrying
      ``fit_diagnostics`` (where ``$.feature_attributions`` is stored).
    - ``level="local"`` queries deduped ``forecast_predictions`` rows carrying non-null
      ``explanations`` JSON per forecast horizon step.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    if level not in ("global", "local"):
        raise ValueError(f"level must be 'global' or 'local', got {level!r}")
    if (ts_ids is not None and not ts_ids) or (models is not None and not models):
        return []
    resolved = resolve_settings(settings)
    clauses = ["run_id=@run_id", "ensemble_id IS NULL"]
    params: list[Any] = [
        bigquery.ScalarQueryParameter("run_id", "STRING", run_id),
        bigquery.ScalarQueryParameter("limit", "INT64", limit),
    ]
    if ts_ids is not None:
        clauses.append("ts_id IN UNNEST(@ts_ids)")
        params.append(bigquery.ArrayQueryParameter("ts_ids", "STRING", list(ts_ids)))
    if models is not None:
        clauses.append("model_type IN UNNEST(@models)")
        params.append(bigquery.ArrayQueryParameter("models", "STRING", list(models)))

    if level == "local":
        clauses.append("explanations IS NOT NULL")
        where_sql = " AND ".join(clauses)
        sql = (
            "SELECT ts_id, model_type, compute_engine, forecast_date, yhat, "
            "TO_JSON_STRING(explanations) AS explanations "
            f"FROM `{resolved.registry_table_ref('forecast_predictions')}` "
            f"WHERE {where_sql} "
            "QUALIFY ROW_NUMBER() OVER ("
            "PARTITION BY run_id, ts_id, model_type, ensemble_id, forecast_date "
            "ORDER BY created_at DESC NULLS LAST) = 1 "
            "ORDER BY ts_id, model_type, forecast_date LIMIT @limit"
        )
    else:
        clauses.append("fold_id IS NULL")
        clauses.append("fit_diagnostics IS NOT NULL")
        where_sql = " AND ".join(clauses)
        sql = (
            "SELECT ts_id, model_type, compute_engine, "
            "TO_JSON_STRING(fit_diagnostics) AS fit_diagnostics "
            f"FROM `{resolved.registry_table_ref('forecast_metadata')}` "
            f"WHERE {where_sql} "
            "QUALIFY ROW_NUMBER() OVER ("
            "PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id "
            "ORDER BY created_at DESC NULLS LAST) = 1 "
            "ORDER BY ts_id, model_type LIMIT @limit"
        )

    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_feature_attributions failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]
