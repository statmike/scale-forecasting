"""BigQuery ML CREATE MODEL DDL and covariate training select renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...backtest.geometry import training_width
from ...features.feature_engineering import holiday_frame
from ..bigquery_names import model_ref, registry_of, sanitize_identifier, source_ref
from .identifiers import CONFIDENCE_LEVEL as _CONFIDENCE_LEVEL
from .identifiers import MODEL_TYPE as _MODEL_TYPE
from .identifiers import POSTHOLIDAY_DAYS as _POSTHOLIDAY_DAYS
from .identifiers import PREHOLIDAY_DAYS as _PREHOLIDAY_DAYS
from .identifiers import cutoff_expr as _cutoff_expr
from .identifiers import freq_for as _freq
from .identifiers import quote_bq_ident, quote_sql_string
from .identifiers import series_filter as _series_filter
from .identifiers import snapshot_clause as _snapshot_clause

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...config_schema import RunConfig


def trained_horizon(cfg: RunConfig, *, fold: bool) -> int:
    """How many steps a native model must be *trained* to emit — the ceiling on its forecast.

    BQML bakes this into the model at ``CREATE MODEL`` time and ``ML.FORECAST`` cannot exceed it,
    so the only safe rule is that a model is created for exactly what it will be asked. There are
    two askers and they want different numbers:

    * the **final** model forecasts ``data.horizon`` steps past the end of history;
    * a **fold** model forecasts ``gap + backtest.horizon`` — it reaches *across* the embargo,
      because its origin is its last training date and the scored window starts ``gap`` later.

    Training every model at ``data.horizon`` is what this function replaced, and it made an embargo
    plus a trained native model a hard BigQuery error even when the two horizons matched exactly:
    ``gap=3`` with a 28-step fold asks 31 steps of a model that holds 28. Read `_forecast_source`
    beside this — the two must not drift, and `tests/unit/test_bigquery_sql.py` pins them together.
    """
    if fold:
        return cfg.backtest.gap + cfg.backtest.horizon
    return cfg.data.horizon


def xreg_cols(cfg: RunConfig, model_name: str) -> list[str]:
    """Return active known-future exogenous columns for ``model_name`` (``[]`` if univariate)."""
    from ...features import effective_config_for_model
    from ...models import base_model_name, get_model

    if base_model_name(model_name) not in _MODEL_TYPE:
        return []
    model_cfg = effective_config_for_model(cfg, get_model(model_name), model_name)
    return list(model_cfg.features.known_future_covariates)


_xreg_cols = xreg_cols


def timesfm_cov_cols(cfg: RunConfig, model_name: str) -> tuple[list[str], list[str]]:
    """Return ``(future_covariate_cols, past_covariate_cols)`` for ``timesfm``."""
    from ...features import effective_config_for_model, resolve_model_variant
    from ...models import base_model_name, get_model
    from ...models.bigquery_native import resolve_timesfm_params

    if base_model_name(model_name) != "timesfm":
        return [], []
    spec = resolve_model_variant(cfg, model_name)
    tf_model, _ = resolve_timesfm_params(spec.clean_params)
    if tf_model in ("TimesFM 2.0", "TimesFM 2.5"):
        return [], []
    model_cfg = effective_config_for_model(cfg, get_model(model_name), model_name)
    fut_cols = list(model_cfg.features.known_future_covariates)
    past_cols = [c for c in model_cfg.features.past_covariates if c not in set(fut_cols)]
    return fut_cols, past_cols


def bqml_options(cfg: RunConfig, model_name: str, *, fold: bool = False) -> dict[str, Any]:
    """The resolved model parameters, as an ordered dict — one source of truth for two uses.

    For the ARIMA models this is the ``CREATE MODEL`` ``OPTIONS(...)`` body *and* the
    ``best_params`` JSON on each ``forecast_metadata`` row — the registry records what trained.
    When ``features.future_covariates`` (or ``exog``) is configured on ``arima_plus`` (and not
    stripped by an ``@univariate`` tag), ``model_type`` upgrades from ``ARIMA_PLUS`` to
    ``ARIMA_PLUS_XREG``.
    TimesFM has no ``CREATE MODEL``; `_render_options` never sees its dict, but ``run`` still
    stamps ``best_params`` for every model, so we return the resolved ``AI.FORECAST`` arguments here
    — keeping the metadata row's provenance non-NULL and meaningful across both native shapes.

    ``fold`` selects which horizon the model is trained for; see `trained_horizon`.
    """
    freq, _ = _freq(cfg)
    horizon = trained_horizon(cfg, fold=fold)
    from ...features import resolve_model_variant
    from ...models import base_model_name

    base_name = base_model_name(model_name)
    if base_name not in _MODEL_TYPE:  # timesfm — serverless AI.FORECAST, no OPTIONS clause
        from ...models.bigquery_native import resolve_timesfm_params

        spec = resolve_model_variant(cfg, model_name)
        tf_model, tf_ctx = resolve_timesfm_params(spec.clean_params)
        fut_cols, past_cols = timesfm_cov_cols(cfg, model_name)
        tf_opts: dict[str, Any] = {
            "model_type": "TimesFM (AI.FORECAST)",
            "id_cols": [cfg.data.ts_id_col],
            "timestamp_col": cfg.data.date_col,
            "data_col": cfg.data.target_col,
            "horizon": horizon,
            "confidence_level": _CONFIDENCE_LEVEL,
        }
        if fut_cols or past_cols:
            tf_opts["target_cols"] = [cfg.data.target_col]
            if fut_cols:
                tf_opts["future_covariate_cols"] = fut_cols
            if past_cols:
                tf_opts["past_covariate_cols"] = past_cols
            tf_opts["model"] = tf_model or "TimesFM 3.0"
        elif tf_model is not None:
            tf_opts["model"] = tf_model
        if tf_ctx is not None:
            tf_opts["context_window"] = tf_ctx
        return tf_opts
    from ...models.bigquery_native import resolve_arima_plus_params

    spec = resolve_model_variant(cfg, model_name)
    extra_arima_opts = resolve_arima_plus_params(spec.clean_params)
    xreg_cols = _xreg_cols(cfg, model_name)
    bqml_type = "ARIMA_PLUS_XREG" if xreg_cols else _MODEL_TYPE[base_name]
    opts: dict[str, Any] = {
        "model_type": bqml_type,
        "time_series_id_col": cfg.data.ts_id_col,
        "time_series_timestamp_col": cfg.data.date_col,
        "time_series_data_col": cfg.data.target_col,
        "horizon": horizon,
        "data_frequency": freq,
    }
    opts.update(extra_arima_opts)
    return opts


def _render_option_value(value: Any) -> str:
    """Format a single BigQuery ``OPTIONS(...)`` value (bool, list, string, or number)."""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, str):
        return quote_sql_string(value)
    if isinstance(value, list):
        return "[" + ", ".join(_render_option_value(v) for v in value) + "]"
    return str(value)


def _render_options(opts: dict[str, Any]) -> str:
    """Render an options dict to the ``OPTIONS(...)`` body (strings quoted, booleans/arrays)."""
    lines = []
    for key, value in opts.items():
        rendered = _render_option_value(value)
        lines.append(f"  {key} = {rendered}")
    return "OPTIONS(\n" + ",\n".join(lines) + "\n)"


def build_custom_holiday_cte(cfg: RunConfig) -> str:
    """Render the ``custom_holiday`` CTE from `features.holiday_frame`, or ``""`` if none.

    Emits one row per (holiday, occurrence) — ``region``, sanitized ``holiday_name``,
    ``primary_date``, and a symmetric ``preholiday_days`` / ``postholiday_days`` window — via a
    ``UNNEST([STRUCT(...), ...])`` literal. ``region`` is the joined ISO code(s) so the model treats
    these as *the* holiday calendar (no built-in ``holiday_region`` option, matching the Python
    suite which models only the configured countries). BQML only applies holidays that fall inside a
    daily/weekly training span longer than a year, so the generous calendar window is self-trimming.
    """
    codes = cfg.features.holidays
    if not codes:
        return ""
    frame = holiday_frame(cfg)
    if frame.empty:
        return ""
    region = sanitize_identifier("_".join(codes))
    rows = []
    for ds, name in zip(frame["ds"], frame["holiday"], strict=True):
        holiday_name = sanitize_identifier(str(name))
        primary = ds.date().isoformat()
        rows.append(
            f"    STRUCT('{region}' AS region, '{holiday_name}' AS holiday_name, "
            f"DATE '{primary}' AS primary_date, "
            f"{_PREHOLIDAY_DAYS} AS preholiday_days, {_POSTHOLIDAY_DAYS} AS postholiday_days)"
        )
    return "custom_holiday AS (\n  SELECT * FROM UNNEST([\n" + ",\n".join(rows) + "\n  ])\n)"


def _train_window_where(
    cfg: RunConfig, source: str, back_steps: int | None, *, snapshot_millis: int | None = None
) -> list[str]:
    """The training-window date predicates for a model fit (``[]`` = train on all history).

    ``back_steps=None`` is the **final, true-future** fit: no date bound, train on everything.
    Otherwise the fit is a backtest fold: ``ds <= cutoff`` (expanding), plus a lower
    ``ds > cutoff - window`` bound for the sliding scheme so the window is fixed-width — mirroring
    ``backtest.make_folds``'s ``expanding`` vs ``sliding`` ``train_start``. The width comes from
    `backtest.training_width`, the same call the Python path makes, so "how wide is a sliding
    window" has one answer across the two engines rather than two that happen to agree.
    """
    if back_steps is None:
        return []
    q_datec = quote_bq_ident(cfg.data.date_col)
    conds = [
        f"{q_datec} <= {_cutoff_expr(cfg, source, back_steps, snapshot_millis=snapshot_millis)}"
    ]
    if cfg.backtest.scheme == "sliding":
        lower = _cutoff_expr(
            cfg, source, back_steps + training_width(cfg), snapshot_millis=snapshot_millis
        )
        conds.append(f"{q_datec} > {lower}")
    return conds


def _training_select(
    cfg: RunConfig,
    source: str,
    *,
    xreg_cols: Sequence[str] = (),
    back_steps: int | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """The ``training_data`` SELECT: id/timestamp/target (+ xreg_cols) over the training window.

    ``back_steps=None`` trains on **all** history (the final true-future fit); an int restricts to a
    backtest fold's window (see `_train_window_where`).
    """
    cols = [
        quote_bq_ident(col)
        for col in (cfg.data.ts_id_col, cfg.data.date_col, cfg.data.target_col, *xreg_cols)
    ]
    where = _train_window_where(cfg, source, back_steps, snapshot_millis=snapshot_millis)
    sfilter = _series_filter(cfg, source, cfg.data.ts_id_col, snapshot_millis=snapshot_millis)
    if sfilter:
        where.append(sfilter)
    clause = f"\n  WHERE {' AND '.join(where)}" if where else ""
    snap = _snapshot_clause(snapshot_millis)
    return f"SELECT {', '.join(cols)}\n  FROM `{source}`{snap}{clause}"


def _future_xreg_select(
    cfg: RunConfig,
    source: str,
    xreg_cols: Sequence[str],
    *,
    horizon: int,
    back_steps: int | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """Render the future exogenous SELECT for ``ML.FORECAST`` / ``ML.EXPLAIN_FORECAST``.

    * **Backtest fold (`back_steps is not None`):** selects actual post-cutoff rows ``ds > cutoff``
      (bounded above by ``cutoff + horizon`` when ``back_steps > horizon``) from the source table.
    * **Final true-future forecast (`back_steps is None`):** projects ``horizon`` future dates past
      each series' ``MAX(ds)`` using the trailing ``horizon`` rows of that series in chronological
      order (repeating the earliest row when a series is shorter than ``horizon``), matching the
      Python worker's recency-window future exogenous stand-in.
    """
    q_idc = quote_bq_ident(cfg.data.ts_id_col)
    q_datec = quote_bq_ident(cfg.data.date_col)
    q_xreg = [quote_bq_ident(col) for col in xreg_cols]
    snap = _snapshot_clause(snapshot_millis)
    sfilter = _series_filter(cfg, source, cfg.data.ts_id_col, snapshot_millis=snapshot_millis)
    if back_steps is not None:
        cols = [q_idc, q_datec, *q_xreg]
        cutoff = _cutoff_expr(cfg, source, back_steps, snapshot_millis=snapshot_millis)
        where = [f"{q_datec} > {cutoff}"]
        if back_steps > horizon:
            upper = _cutoff_expr(cfg, source, back_steps - horizon, snapshot_millis=snapshot_millis)
            where.append(f"{q_datec} <= {upper}")
        if sfilter:
            where.append(sfilter)
        return f"SELECT {', '.join(cols)} FROM `{source}`{snap} WHERE {' AND '.join(where)}"

    _, unit = _freq(cfg)
    where_clause = f" WHERE {sfilter}" if sfilter else ""
    xreg_list = ", ".join(q_xreg)
    if unit == "HOUR":
        step_date_expr = "TIMESTAMP_ADD(TIMESTAMP(_max_ds), INTERVAL _step HOUR)"
    else:
        step_date_expr = f"DATE_ADD(_max_ds, INTERVAL _step {unit})"
    return (
        f"SELECT {q_idc}, {step_date_expr} AS {q_datec}, {xreg_list} "
        f"FROM ("
        f"SELECT {q_idc}, {xreg_list}, "
        f"MAX({q_datec}) OVER (PARTITION BY {q_idc}) AS _max_ds, "
        f"ROW_NUMBER() OVER (PARTITION BY {q_idc} ORDER BY {q_datec} DESC) AS _rev_rn, "
        f"COUNT(*) OVER (PARTITION BY {q_idc}) AS _n_rows "
        f"FROM `{source}`{snap}{where_clause}"
        f") CROSS JOIN UNNEST(GENERATE_ARRAY(1, {horizon})) AS _step "
        f"WHERE _rev_rn = LEAST({horizon} - _step + 1, _n_rows)"
    )


def build_create_model_sql(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
    back_steps: int | None = None,
    fold_id: int | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """``CREATE OR REPLACE MODEL`` for an ARIMA_PLUS / ARIMA_PLUS_XREG native model.

    ``back_steps=None`` (default) is the **final** model: trained on *all* history so its forecast
    is a true beyond-data forecast (parity with the Spark final fit). A ``back_steps``/``fold_id``
    pair builds a **backtest fold** model — trained on ``ds <= cutoff`` — into a fold-suffixed
    object.
    When holidays are configured the ``AS`` clause takes the named-subquery form
    (``training_data AS (...), custom_holiday AS (...)``); otherwise it is a plain training query.
    TimesFM has no CREATE MODEL — see `build_forecast_insert_sql`.

    The model object goes to ``registry_dataset`` (default: ``dataset``) while the training data is
    read from ``dataset`` — see `registry_of`.
    """
    from ...features import effective_config_for_model
    from ...models import get_model

    model_cfg = effective_config_for_model(cfg, get_model(model_name), model_name)
    xreg_cols = _xreg_cols(cfg, model_name)
    ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset), fold_id=fold_id)
    source = source_ref(cfg, dataset)
    # A fold model is trained for the fold's request (which reaches across the embargo), the final
    # model for the shipped forecast. `back_steps` is exactly the "is this a fold" signal.
    options = _render_options(bqml_options(cfg, model_name, fold=back_steps is not None))
    training = _training_select(
        cfg,
        source,
        xreg_cols=xreg_cols,
        back_steps=back_steps,
        snapshot_millis=snapshot_millis,
    )
    holiday_cte = build_custom_holiday_cte(model_cfg)
    if holiday_cte:
        body = f"  training_data AS (\n    {training}\n  ),\n  {holiday_cte}"
        as_clause = f"AS (\n{body}\n)"
    else:
        as_clause = f"AS (\n  {training}\n)"
    return f"CREATE OR REPLACE MODEL {ref}\n{options}\n{as_clause};"


future_xreg_select = _future_xreg_select
render_option_value = _render_option_value
render_options = _render_options
train_window_where = _train_window_where
training_select = _training_select
