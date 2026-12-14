"""BigQuery ML ML.FORECAST, ML.EXPLAIN_FORECAST, and AI.FORECAST (TimesFM) SQL renderers."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..bigquery_names import model_ref, registry_of, source_ref
from .identifiers import CONFIDENCE_LEVEL as _CONFIDENCE_LEVEL
from .identifiers import MODEL_TYPE as _MODEL_TYPE
from .identifiers import quote_bq_ident, quote_sql_string
from .identifiers import series_filter as _series_filter
from .identifiers import snapshot_clause as _snapshot_clause
from .training import future_xreg_select as _future_xreg_select
from .training import timesfm_cov_cols, trained_horizon
from .training import train_window_where as _train_window_where
from .training import xreg_cols as _xreg_cols

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...config_schema import RunConfig


def _timesfm_numeric_expr(col: str) -> str:
    """Render a BOOL/INT64/FLOAT64-safe numeric coercion expression for ``AI.FORECAST``."""
    q_col = quote_bq_ident(col)
    return (
        f"IF({q_col} IS NULL, CAST(NULL AS FLOAT64), "
        f"COALESCE(SAFE_CAST(CAST({q_col} AS STRING) AS FLOAT64), "
        f"IF(LOWER(CAST({q_col} AS STRING)) = 'true', 1.0, 0.0))) AS {q_col}"
    )


def _timesfm_covariate_input_select(
    cfg: RunConfig,
    source: str,
    fut_cols: Sequence[str],
    past_cols: Sequence[str],
    *,
    horizon: int,
    back_steps: int | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """Render the historical + future covariate input table expression for ``AI.FORECAST``."""
    idc, datec, targetc = cfg.data.ts_id_col, cfg.data.date_col, cfg.data.target_col
    q_idc, q_datec, q_targetc = (
        quote_bq_ident(idc),
        quote_bq_ident(datec),
        quote_bq_ident(targetc),
    )
    where = _train_window_where(cfg, source, back_steps, snapshot_millis=snapshot_millis)
    sfilter = _series_filter(cfg, source, idc, snapshot_millis=snapshot_millis)
    if sfilter:
        where.append(sfilter)
    clause = f" WHERE {' AND '.join(where)}" if where else ""
    snap = _snapshot_clause(snapshot_millis)
    all_covs = [*fut_cols, *past_cols]
    hist_cov_exprs = ", ".join(_timesfm_numeric_expr(c) for c in all_covs)
    hist_select = (
        f"SELECT {q_idc}, {q_datec}, CAST({q_targetc} AS FLOAT64) AS {q_targetc}, {hist_cov_exprs} "
        f"FROM `{source}`{snap}{clause}"
    )
    if not fut_cols:
        return hist_select
    fut_inner = _future_xreg_select(
        cfg,
        source,
        fut_cols,
        horizon=horizon,
        back_steps=back_steps,
        snapshot_millis=snapshot_millis,
    )
    fut_cov_exprs = [
        *(_timesfm_numeric_expr(c) for c in fut_cols),
        *(f"CAST(NULL AS FLOAT64) AS {quote_bq_ident(c)}" for c in past_cols),
    ]
    fut_select = (
        f"SELECT {q_idc}, {q_datec}, CAST(NULL AS FLOAT64) AS {q_targetc}, "
        f"{', '.join(fut_cov_exprs)} FROM ({fut_inner})"
    )
    return f"{hist_select}\n    UNION ALL\n    {fut_select}"


def _forecast_source(
    cfg: RunConfig,
    model_name: str,
    dataset: str,
    *,
    registry_dataset: str | None = None,
    back_steps: int | None = None,
    fold_id: int | None = None,
    horizon: int | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """The ``ML.FORECAST`` / ``AI.FORECAST`` table expression producing a forecast.

    ``back_steps=None`` is the **final true-future** forecast (from the all-history model /
    all-history TimesFM history); an int is a **backtest fold** forecast (from the fold model /
    ``ds <= cutoff`` TimesFM history). ``horizon`` defaults to ``data.horizon`` for the final
    forecast and ``backtest.gap + backtest.horizon`` for a fold. Both yield ``forecast_timestamp`` /
    ``forecast_value`` / ``prediction_interval_{lower,upper}_bound`` plus the id column.

    A fold forecast reaches **across** the embargo rather than starting after it, because a model's
    forecast origin is its last training date and BQML gives no way to move it. The extra ``gap``
    dates come back with the rest and `build_eval_query` drops them, which is the same thing
    `backtest._forecast_validation` does on the Python side. At the default ``gap`` of 0 the two
    expressions are identical to what they were.
    """
    from ...features import resolve_model_variant
    from ...models import base_model_name

    source = source_ref(cfg, dataset)
    idc, datec, targetc = cfg.data.ts_id_col, cfg.data.date_col, cfg.data.target_col
    q_idc, q_datec, q_targetc = (
        quote_bq_ident(idc),
        quote_bq_ident(datec),
        quote_bq_ident(targetc),
    )
    # The same function the CREATE MODEL reads, so a model is never asked for more than it was
    # trained to emit. Two expressions that happened to agree is how they came to disagree.
    h = horizon if horizon is not None else trained_horizon(cfg, fold=back_steps is not None)
    base_name = base_model_name(model_name)

    if base_name == "timesfm":
        from ...models.bigquery_native import resolve_timesfm_params

        spec = resolve_model_variant(cfg, model_name)
        tf_model, tf_ctx = resolve_timesfm_params(spec.clean_params)
        fut_cols, past_cols = timesfm_cov_cols(cfg, model_name)
        if fut_cols or past_cols:
            cov_input = _timesfm_covariate_input_select(
                cfg,
                source,
                fut_cols,
                past_cols,
                horizon=h,
                back_steps=back_steps,
                snapshot_millis=snapshot_millis,
            )
            cov_args = ""
            if past_cols:
                past_list = ", ".join(quote_sql_string(c) for c in past_cols)
                cov_args += f"\n    past_covariate_cols => [{past_list}],"
            if fut_cols:
                fut_list = ", ".join(quote_sql_string(c) for c in fut_cols)
                cov_args += f"\n    future_covariate_cols => [{fut_list}],"
            eff_tf_model = tf_model or "TimesFM 3.0"
            ctx_arg = f",\n    context_window => {tf_ctx}" if tf_ctx is not None else ""
            return (
                "(\n"
                f"  SELECT\n"
                f"    {q_idc},\n"
                f"    TIMESTAMP({q_datec}) AS forecast_timestamp,\n"
                f"    {q_targetc}.value AS forecast_value,\n"
                f"    {q_targetc}.prediction_interval_lower_bound AS "
                f"prediction_interval_lower_bound,\n"
                f"    {q_targetc}.prediction_interval_upper_bound AS "
                f"prediction_interval_upper_bound\n"
                f"  FROM AI.FORECAST(\n"
                f"    ({cov_input}),\n"
                f"    target_cols => [{quote_sql_string(targetc)}],\n"
                f"    timestamp_col => {quote_sql_string(datec)},\n"
                f"    id_cols => [{quote_sql_string(idc)}],{cov_args}\n"
                f"    model => {quote_sql_string(eff_tf_model)},\n"
                f"    horizon => {h},\n"
                f"    confidence_level => {_CONFIDENCE_LEVEL}{ctx_arg})\n"
                ")"
            )

        where = _train_window_where(cfg, source, back_steps, snapshot_millis=snapshot_millis)
        sfilter = _series_filter(cfg, source, idc, snapshot_millis=snapshot_millis)
        if sfilter:
            where.append(sfilter)
        clause = f" WHERE {' AND '.join(where)}" if where else ""
        snap = _snapshot_clause(snapshot_millis)
        inner = f"SELECT {q_idc}, {q_datec}, {q_targetc} FROM `{source}`{snap}{clause}"
        extra = ""
        if tf_model is not None:
            extra += f",\n    model => {quote_sql_string(tf_model)}"
        if tf_ctx is not None:
            extra += f",\n    context_window => {tf_ctx}"
        return (
            "AI.FORECAST(\n"
            f"    ({inner}),\n"
            f"    data_col => {quote_sql_string(targetc)},\n"
            f"    timestamp_col => {quote_sql_string(datec)},\n"
            f"    id_cols => [{quote_sql_string(idc)}],\n"
            f"    horizon => {h},\n"
            f"    confidence_level => {_CONFIDENCE_LEVEL}{extra})"
        )

    ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset), fold_id=fold_id)
    struct = f"STRUCT({h} AS horizon, {_CONFIDENCE_LEVEL} AS confidence_level)"
    xreg_cols = _xreg_cols(cfg, model_name)
    if xreg_cols:
        future_xreg = _future_xreg_select(
            cfg,
            source,
            xreg_cols,
            horizon=h,
            back_steps=back_steps,
            snapshot_millis=snapshot_millis,
        )
        return f"ML.FORECAST(MODEL {ref}, {struct}, ({future_xreg}))"
    return f"ML.FORECAST(MODEL {ref}, {struct})"


def _explain_json_expr(xreg_cols: Sequence[str], alias: str = "_ex") -> str:
    """Render a BigQuery ``TO_JSON(STRUCT(...))`` matching Tier 2 ``explanations`` JSON."""
    p = f"{alias}." if alias else ""
    seasonal = (
        f"COALESCE({p}seasonal_period_yearly, 0.0) + "
        f"COALESCE({p}seasonal_period_quarterly, 0.0) + "
        f"COALESCE({p}seasonal_period_monthly, 0.0) + "
        f"COALESCE({p}seasonal_period_weekly, 0.0) + "
        f"COALESCE({p}seasonal_period_daily, 0.0)"
    )
    baseline = f"ROUND(COALESCE({p}trend, 0.0) + {seasonal}, 6)"
    attr_fields = [
        f"ROUND(COALESCE({p}trend, 0.0), 6) AS trend",
        f"ROUND({seasonal}, 6) AS seasonal",
        f"ROUND(COALESCE({p}holiday_effect, 0.0), 6) AS holiday_effect",
    ]
    for col in xreg_cols:
        q_col = quote_bq_ident(col)
        q_attr = quote_bq_ident(f"attribution_{col}")
        attr_fields.append(f"ROUND(COALESCE({p}{q_attr}, 0.0), 6) AS {q_col}")
    return (
        f"TO_JSON(STRUCT({baseline} AS baseline_score, "
        f"STRUCT({', '.join(attr_fields)}) AS attributions))"
    )


def build_explain_forecast_query(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
    snapshot_millis: int | None = None,
) -> str | None:
    """Render ``SELECT * FROM ML.EXPLAIN_FORECAST(...) WHERE time_series_type = 'forecast'``.

    Returns ``None`` for serverless ``timesfm`` (which has no ``ML.EXPLAIN_FORECAST`` surface).
    Used by `bigquery_engine` to extract Tier 1 global feature attributions
    (``forecast_metadata.fit_diagnostics["feature_attributions"]``) and Tier 2 per-step
    attributions (``forecast_predictions.explanations``).
    """
    from ...models import base_model_name

    if base_model_name(model_name) not in _MODEL_TYPE:
        return None
    ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset))
    h = trained_horizon(cfg, fold=False)
    struct = f"STRUCT({h} AS horizon, {_CONFIDENCE_LEVEL} AS confidence_level)"
    xreg_cols = _xreg_cols(cfg, model_name)
    if xreg_cols:
        source = source_ref(cfg, dataset)
        future_xreg = _future_xreg_select(
            cfg,
            source,
            xreg_cols,
            horizon=h,
            back_steps=None,
            snapshot_millis=snapshot_millis,
        )
        call = f"ML.EXPLAIN_FORECAST(MODEL {ref}, {struct}, ({future_xreg}))"
    else:
        call = f"ML.EXPLAIN_FORECAST(MODEL {ref}, {struct})"
    q_idc = quote_bq_ident(cfg.data.ts_id_col)
    return (
        f"SELECT *\n"
        f"FROM {call}\n"
        f"WHERE time_series_type = 'forecast'\n"
        f"ORDER BY {q_idc}, time_series_timestamp;"
    )


# Columns written to forecast_predictions, in DDL order (shared by the INSERT).
_PRED_COLS = (
    "run_id, ts_id, model_type, compute_engine, forecast_date, "
    "yhat, yhat_raw, yhat_adjusted, yhat_lower, yhat_upper, quantiles, created_at"
)
PRED_COLS = _PRED_COLS
_PRED_COLS_EXPLAIN = (
    "run_id, ts_id, model_type, compute_engine, forecast_date, "
    "yhat, yhat_raw, yhat_adjusted, yhat_lower, yhat_upper, quantiles, explanations, created_at"
)
PRED_COLS_EXPLAIN = _PRED_COLS_EXPLAIN


def _sql_clamp_expr(expr: str, floor_val: float | None, cap_val: float | None) -> str:
    """Wrap SQL ``expr`` in ``GREATEST`` / ``LEAST`` when physical bounds are configured."""
    out = expr
    if cap_val is not None:
        out = f"LEAST({out}, {float(cap_val)})"
    if floor_val is not None:
        out = f"GREATEST({out}, {float(floor_val)})"
    return out


def build_forecast_insert_sql(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """``INSERT INTO forecast_predictions`` the **true beyond-data** forecast for one native model.

    The showpiece statement: one query forecasts every series' next ``data.horizon`` steps from a
    model fit on *all* history and lands canonical prediction rows with
    ``compute_engine='bigquery'`` — directly comparable to the Spark models' true-future rows.
    ``forecast_timestamp`` → ``DATE()`` → ``forecast_date``; the interval bounds map to
    ``yhat_lower`` / ``yhat_upper``;
    ``quantiles`` is NULL (native models emit an interval, not an arbitrary quantile set).

    ``created_at`` is ``CURRENT_TIMESTAMP()`` — the statement's own clock rather than a value
    passed in, because this path writes rows from inside BigQuery and has no Python row to stamp.
    It is what lets a re-run of this INSERT beat its predecessor on read; see
    `registry.rows.cell_dedup_key`.

    ``forecast_value`` is written three times, into ``yhat``, ``yhat_raw`` and ``yhat_adjusted``.
    BigQuery ML applies no bias correction, so this engine has one arm and the three columns are
    genuinely the same number — writing it out is what keeps ``yhat_raw`` meaning "the model's own
    output" for every row in the table, rather than "the model's own output, unless a native model
    wrote the row, in which case NULL". When ``output.floor``, ``output.cap``, or
    ``output.integer_rounding`` is configured, ``yhat``, ``yhat_adjusted``, ``yhat_lower``, and
    ``yhat_upper`` are clamped and rounded in SQL while ``yhat_raw`` preserves the raw
    ``forecast_value``.
    """
    dataset_q = f"`{registry_of(dataset, registry_dataset)}.forecast_predictions`"
    q_idc = quote_bq_ident(cfg.data.ts_id_col)
    xreg_cols = _xreg_cols(cfg, model_name)
    if xreg_cols:
        ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset))
        h = trained_horizon(cfg, fold=False)
        struct = f"STRUCT({h} AS horizon, {_CONFIDENCE_LEVEL} AS confidence_level)"
        source = source_ref(cfg, dataset)
        future_xreg = _future_xreg_select(
            cfg,
            source,
            xreg_cols,
            horizon=h,
            back_steps=None,
            snapshot_millis=snapshot_millis,
        )
        explain_json = _explain_json_expr(xreg_cols, alias="_ex")
        forecast = (
            f"(\n"
            f"  SELECT\n"
            f"    _f.{q_idc}, _f.forecast_timestamp, _f.forecast_value,\n"
            f"    _f.prediction_interval_lower_bound, _f.prediction_interval_upper_bound,\n"
            f"    {explain_json} AS _explanations\n"
            f"  FROM ML.FORECAST(MODEL {ref}, {struct}, ({future_xreg})) _f\n"
            f"  LEFT JOIN (\n"
            f"    SELECT * FROM ML.EXPLAIN_FORECAST(MODEL {ref}, {struct}, ({future_xreg}))\n"
            f"    WHERE time_series_type = 'forecast'\n"
            f"  ) _ex\n"
            f"  ON _ex.{q_idc} = _f.{q_idc} AND _ex.time_series_timestamp = _f.forecast_timestamp\n"
            f")"
        )
    else:
        forecast = _forecast_source(
            cfg,
            model_name,
            dataset,
            registry_dataset=registry_dataset,
            snapshot_millis=snapshot_millis,
        )
    pred_cols = _PRED_COLS_EXPLAIN if xreg_cols else _PRED_COLS
    expl_select = " _explanations," if xreg_cols else ""
    expl_inner = ", _explanations" if xreg_cols else ""
    fl = cfg.output.floor
    cp = cfg.output.cap
    rmode = cfg.output.integer_rounding
    if fl is None and cp is None and rmode == "none":
        return (
            f"INSERT INTO {dataset_q}\n"
            f"  ({pred_cols})\n"
            f"SELECT\n"
            f"  @run_id, {q_idc}, {quote_sql_string(model_name)}, 'bigquery',\n"
            f"  DATE(forecast_timestamp), forecast_value, forecast_value, forecast_value,\n"
            f"  prediction_interval_lower_bound, prediction_interval_upper_bound,"
            f" NULL,{expl_select}\n"
            f"  CURRENT_TIMESTAMP()\n"
            f"FROM {forecast};"
        )

    val_c = _sql_clamp_expr("forecast_value", fl, cp)
    lo_c = _sql_clamp_expr("prediction_interval_lower_bound", fl, cp)
    hi_c = _sql_clamp_expr("prediction_interval_upper_bound", fl, cp)
    if rmode == "none":
        yhat_r, lo_r, hi_r = "_val_c", "_lo_c", "_hi_c"
    elif rmode in ("round", "ceil", "floor"):
        fn = rmode.upper()
        yhat_r, lo_r, hi_r = f"{fn}(_val_c)", f"{fn}(_lo_c)", f"{fn}(_hi_c)"
    else:
        yhat_r = _sql_clamp_expr(
            f"ROUND(SUM(_val_c) OVER (PARTITION BY {q_idc} ORDER BY forecast_timestamp)) "
            f"- COALESCE(ROUND(SUM(_val_c) OVER (PARTITION BY {q_idc} ORDER BY forecast_timestamp "
            f"ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)), 0.0)",
            fl,
            cp,
        )
        lo_r, hi_r = "ROUND(_lo_c)", "ROUND(_hi_c)"

    return (
        f"INSERT INTO {dataset_q}\n"
        f"  ({pred_cols})\n"
        f"SELECT\n"
        f"  @run_id, {q_idc}, {quote_sql_string(model_name)}, 'bigquery',\n"
        f"  DATE(forecast_timestamp), _yhat_r, forecast_value, _yhat_r,\n"
        f"  LEAST(_lo_r, _yhat_r), GREATEST(_hi_r, _yhat_r), NULL,{expl_select}\n"
        f"  CURRENT_TIMESTAMP()\n"
        f"FROM (\n"
        f"  SELECT\n"
        f"    {q_idc}, forecast_timestamp, forecast_value{expl_inner},\n"
        f"    {yhat_r} AS _yhat_r,\n"
        f"    {lo_r} AS _lo_r,\n"
        f"    {hi_r} AS _hi_r\n"
        f"  FROM (\n"
        f"    SELECT\n"
        f"      {q_idc}, forecast_timestamp, forecast_value{expl_inner},\n"
        f"      {val_c} AS _val_c,\n"
        f"      {lo_c} AS _lo_c,\n"
        f"      {hi_c} AS _hi_c\n"
        f"    FROM {forecast}\n"
        f"  )\n"
        f");"
    )


forecast_source = _forecast_source
sql_clamp_expr = _sql_clamp_expr
explain_json_expr = _explain_json_expr
timesfm_covariate_input_select = _timesfm_covariate_input_select
timesfm_numeric_expr = _timesfm_numeric_expr
