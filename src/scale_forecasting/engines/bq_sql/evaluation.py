"""BigQuery SQL backtest evaluation, history, reconciliation, and metadata queries."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..bigquery_names import model_ref, registry_of, source_ref
from .identifiers import MODEL_TYPE as _MODEL_TYPE
from .identifiers import cutoff_expr as _cutoff_expr
from .identifiers import freq_for as _freq
from .identifiers import quote_bq_ident, quote_sql_string
from .identifiers import series_filter as _series_filter
from .identifiers import snapshot_clause as _snapshot_clause
from .inference import build_forecast_insert_sql
from .inference import forecast_source as _forecast_source
from .training import build_create_model_sql

if TYPE_CHECKING:
    from ...config_schema import RunConfig


def build_eval_query(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
    back_steps: int,
    fold_id: int,
    snapshot_millis: int | None = None,
) -> str:
    """A read-back ``SELECT`` of a **backtest fold's** forecast joined to actuals (OOF + metrics).

    Returns ``(ts_id, forecast_date, y_true, yhat, yhat_lower, yhat_upper, cutoff_date,
    horizon_step)`` for the fold's validation window (the ``backtest.horizon`` dates after
    ``cutoff``, all of which have ground truth). The engine groups these by ``ts_id`` and feeds
    `metrics.compute_metrics` — so the metric math is byte-identical to the Python models.
    Intervals are carried so coverage/pinball are real. ``@run_id`` only names the model here;
    this query writes no row.

    ``cutoff_date`` is the fold's last training date, selected rather than left for a reader to
    reconstruct: it is what identifies a fold across engines. ``fold_id`` cannot, because this
    path derives its folds from one global ``MAX(ds)`` while the Python path anchors each series
    on its own last observation, so on a ragged panel the same ordinal is a different window.
    ``horizon_step`` is the 1-based position **within the validation window** — the same thing
    `backtest.py` records — computed by date difference rather than by row position so a missing
    actual shifts nothing.

    **The embargo is subtracted, not carried.** With ``gap > 0`` the forecast reaches ``gap`` dates
    further than the window being scored, so those rows are filtered out and the remaining ones are
    numbered from the window's own first date rather than from the cutoff. Numbering from the cutoff
    would have been the other defensible reading — distance from the origin is what decay is a
    function of — and it loses on comparability: a ``gap=14`` run and a ``gap=0`` run at the same
    horizon would then never share a ``horizon_step`` value, so no degradation curve could be laid
    over the other. The absolute distance is not lost either way; ``cutoff_date`` is on every row.
    """
    source = source_ref(cfg, dataset)
    q_idc = quote_bq_ident(cfg.data.ts_id_col)
    q_datec = quote_bq_ident(cfg.data.date_col)
    q_targetc = quote_bq_ident(cfg.data.target_col)
    forecast = _forecast_source(
        cfg,
        model_name,
        dataset,
        registry_dataset=registry_dataset,
        back_steps=back_steps,
        fold_id=fold_id,
        snapshot_millis=snapshot_millis,
    )
    snap = _snapshot_clause(snapshot_millis)
    _, unit = _freq(cfg)
    # Cross-joined once rather than inlined twice: the same scalar feeds both new columns, and a
    # single named source is what makes the two agree by construction instead of by review.
    cutoff = _cutoff_expr(cfg, source, back_steps, snapshot_millis=snapshot_millis)
    gap = cfg.backtest.gap
    is_subdaily = unit == "HOUR"
    if is_subdaily:
        f_date_expr = "TIMESTAMP(f.forecast_timestamp)"
        s_date_expr = f"TIMESTAMP(s.{q_datec})"
        step_expr = (
            f"TIMESTAMP_DIFF(TIMESTAMP(f.forecast_timestamp), TIMESTAMP(c.cutoff_date), {unit})"
        )
    else:
        f_date_expr = "DATE(f.forecast_timestamp)"
        s_date_expr = f"s.{q_datec}"
        step_expr = f"DATE_DIFF(DATE(f.forecast_timestamp), c.cutoff_date, {unit})"
    embargo = f"\nWHERE {step_expr} > {gap}" if gap else ""
    offset = f" - {gap}" if gap else ""
    return (
        f"SELECT\n"
        f"  f.{q_idc} AS ts_id, {f_date_expr} AS forecast_date,\n"
        f"  s.{q_targetc} AS y_true, f.forecast_value AS yhat,\n"
        f"  f.prediction_interval_lower_bound AS yhat_lower,\n"
        f"  f.prediction_interval_upper_bound AS yhat_upper,\n"
        f"  c.cutoff_date AS cutoff_date,\n"
        f"  {step_expr}{offset} AS horizon_step\n"
        f"FROM {forecast} f\n"
        f"JOIN `{source}`{snap} s\n"
        f"  ON s.{q_idc} = f.{q_idc} AND {s_date_expr} = {f_date_expr}\n"
        f"CROSS JOIN (SELECT {cutoff} AS cutoff_date) c{embargo}\n"
        f"ORDER BY ts_id, forecast_date;"
    )


def build_history_query(
    cfg: RunConfig, dataset: str = "{dataset}", *, snapshot_millis: int | None = None
) -> str:
    """A ``SELECT`` of **all** training history ``(ts_id, ds, y)`` (for MASE/RMSSE scale).

    The scale-free metrics need each series' training actuals as ``y_train``; the engine loads this
    once, groups by ``ts_id``, and passes the per-series history to `metrics.compute_metrics`.
    Post-alignment this is the full series history (the natives train on all of it for the final
    forecast) — a robust, freq-agnostic scale for the fold metrics.
    """
    source = source_ref(cfg, dataset)
    idc, datec, targetc = cfg.data.ts_id_col, cfg.data.date_col, cfg.data.target_col
    q_idc, q_datec, q_targetc = (
        quote_bq_ident(idc),
        quote_bq_ident(datec),
        quote_bq_ident(targetc),
    )
    sfilter = _series_filter(cfg, source, idc, snapshot_millis=snapshot_millis)
    clause = f"\nWHERE {sfilter}" if sfilter else ""
    snap = _snapshot_clause(snapshot_millis)
    extra_cols = ""
    if cfg.hierarchy.enabled:
        hier_cols = sorted(
            {col for level in cfg.hierarchy.levels for col in level}
            - {idc, datec, targetc, "ts_id", "ds", "y"}
        )
        if hier_cols:
            extra_cols = ", " + ", ".join(quote_bq_ident(col) for col in hier_cols)
    return (
        f"SELECT {q_idc} AS ts_id, {q_datec} AS ds, {q_targetc} AS y{extra_cols}\n"
        f"FROM `{source}`{snap}{clause}\n"
        f"ORDER BY ts_id, ds;"
    )


def build_series_ids_query(
    cfg: RunConfig, dataset: str = "{dataset}", *, snapshot_millis: int | None = None
) -> str:
    """A ``SELECT DISTINCT ts_id`` over the source subset — the run's series list (engine-agnostic).

    Feeds the ``n_series`` count and, when backtesting is off, the one unscored ``fold_id=NULL``
    metadata row per ``(series, model)`` (NaN metric panel) that keeps native parity with the Python
    worker's always-emitted metadata row.
    """
    source = source_ref(cfg, dataset)
    idc = cfg.data.ts_id_col
    q_idc = quote_bq_ident(idc)
    sfilter = _series_filter(cfg, source, idc, snapshot_millis=snapshot_millis)
    clause = f"\nWHERE {sfilter}" if sfilter else ""
    snap = _snapshot_clause(snapshot_millis)
    return f"SELECT DISTINCT {q_idc} AS ts_id\nFROM `{source}`{snap}{clause}\nORDER BY ts_id;"


def build_series_count_query(
    cfg: RunConfig, dataset: str = "{dataset}", *, snapshot_millis: int | None = None
) -> str:
    """``SELECT COUNT(DISTINCT ts_id)`` over the same subset `build_series_ids_query` lists.

    The size of the run's series universe without materialising it. The repair path
    (`retry_run`) needs this number and nothing else: a cell that never ran wrote no registry row,
    so "how many cells are missing" can only be answered as *expected minus observed*, and the
    expected side has to come from the source at the run's own snapshot — a later-arriving series
    was never part of this run and must not be counted as a hole in it. Sharing `_series_filter`
    and `_snapshot_clause` with the query that lists the ids is what makes the two agree; deriving
    the count any other way would let the repair invent work.
    """
    source = source_ref(cfg, dataset)
    idc = cfg.data.ts_id_col
    q_idc = quote_bq_ident(idc)
    sfilter = _series_filter(cfg, source, idc, snapshot_millis=snapshot_millis)
    clause = f"\nWHERE {sfilter}" if sfilter else ""
    snap = _snapshot_clause(snapshot_millis)
    return f"SELECT COUNT(DISTINCT {q_idc}) AS n_series\nFROM `{source}`{snap}{clause};"


def build_setup_statements(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
    snapshot_millis: int | None = None,
) -> list[str]:
    """The mutating statements for one native model's **final true-future forecast**, in order.

    ARIMA models: ``[CREATE MODEL (all history), INSERT INTO forecast_predictions]``. TimesFM: just
    the INSERT (no training). The backtest fold statements (`build_create_model_sql` with
    ``back_steps``) and the read-back eval (`build_eval_query`) are *not* here — this renders
    only the always-run true-future path.
    """
    from ...models import base_model_name

    statements: list[str] = []
    if base_model_name(model_name) in _MODEL_TYPE:
        statements.append(
            build_create_model_sql(
                cfg,
                model_name,
                dataset,
                registry_dataset=registry_dataset,
                snapshot_millis=snapshot_millis,
            )
        )
    statements.append(
        build_forecast_insert_sql(
            cfg,
            model_name,
            dataset,
            registry_dataset=registry_dataset,
            snapshot_millis=snapshot_millis,
        )
    )
    return statements


def build_fold_create_statements(
    cfg: RunConfig,
    model_name: str,
    dataset: str,
    fold_id: int,
    back_steps: int,
    *,
    registry_dataset: str | None = None,
    snapshot_millis: int | None = None,
) -> list[str]:
    """The training statements for one backtest fold (``[CREATE MODEL]`` for ARIMA, ``[]`` else).

    TimesFM needs no model object — its fold forecast reads the ``ds <= cutoff`` history directly in
    `build_eval_query` — so it has no fold-training statement.
    """
    from ...models import base_model_name

    if base_model_name(model_name) in _MODEL_TYPE:
        return [
            build_create_model_sql(
                cfg,
                model_name,
                dataset,
                registry_dataset=registry_dataset,
                back_steps=back_steps,
                fold_id=fold_id,
                snapshot_millis=snapshot_millis,
            )
        ]
    return []


def build_fold_drop_statements(
    cfg: RunConfig,
    model_name: str,
    dataset: str,
    fold_id: int,
    *,
    registry_dataset: str | None = None,
) -> list[str]:
    """The cleanup statement for one backtest fold (``[DROP MODEL]`` for ARIMA, ``[]`` else).

    Each fold trains a persisted ``sf_model_{model}_{run_id}_f{k}`` object solely to produce that
    fold's held-out forecast; once `build_eval_query` has read it back the object has no
    further use. Without this it would linger in the dataset — orphaned fold models accumulating
    every run. The *final* true-future model (``fold_id=None``) is deliberately **not** dropped: it
    backs ``forecast_predictions`` and its ``CREATE OR REPLACE`` idempotency (lineage).
    ``IF EXISTS`` keeps the drop safe if a fold's CREATE failed. TimesFM trains no object, so
    nothing to drop.
    """
    from ...models import base_model_name

    if base_model_name(model_name) in _MODEL_TYPE:
        ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset), fold_id=fold_id)
        return [f"DROP MODEL IF EXISTS {ref};"]
    return []


def render_setup_sql(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """All of a model's true-future setup statements joined into one script (snapshot + reading)."""
    return "\n\n".join(
        build_setup_statements(
            cfg,
            model_name,
            dataset,
            registry_dataset=registry_dataset,
            snapshot_millis=snapshot_millis,
        )
    )


def build_arima_evaluate_query(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
) -> str | None:
    """Render ``SELECT * FROM ML.ARIMA_EVALUATE(MODEL ..., STRUCT(FALSE AS ...))``.

    Returns ``None`` for serverless ``timesfm`` (which has no persisted model object).
    """
    from ...models import base_model_name

    if base_model_name(model_name) not in _MODEL_TYPE:
        return None
    ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset))
    q_idc = quote_bq_ident(cfg.data.ts_id_col)
    return (
        f"SELECT *\n"
        f"FROM ML.ARIMA_EVALUATE(MODEL {ref}, STRUCT(FALSE AS show_all_candidate_models))\n"
        f"ORDER BY {q_idc};"
    )


def build_arima_coefficients_query(
    cfg: RunConfig,
    model_name: str,
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
) -> str | None:
    """Render ``SELECT * FROM ML.ARIMA_COEFFICIENTS(MODEL ...)`` for ``ARIMA_PLUS`` models.

    Returns ``None`` for serverless ``timesfm``.
    """
    from ...models import base_model_name

    if base_model_name(model_name) not in _MODEL_TYPE:
        return None
    ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset))
    q_idc = quote_bq_ident(cfg.data.ts_id_col)
    return f"SELECT *\nFROM ML.ARIMA_COEFFICIENTS(MODEL {ref})\nORDER BY {q_idc};"


def build_detect_anomalies_query(
    cfg: RunConfig,
    model_name: str = "arima_plus",
    dataset: str = "{dataset}",
    *,
    registry_dataset: str | None = None,
    anomaly_prob_threshold: float = 0.95,
    cutoff_back_steps: int | None = None,
    run_id: str | None = None,
    snapshot_millis: int | None = None,
) -> str:
    """Render ``ML.DETECT_ANOMALIES`` (``arima_plus``) or ``AI.DETECT_ANOMALIES`` (``timesfm``).

    Normalizes output columns across both engines to:
    ``ts_id, ds, y, is_anomaly, anomaly_probability, lower_bound, upper_bound``.
    """
    from ...errors import ConfigError
    from ...models import base_model_name

    if not (0.0 < float(anomaly_prob_threshold) < 1.0):
        raise ConfigError(
            f"anomaly_prob_threshold={anomaly_prob_threshold!r} must lie strictly in (0.0, 1.0)."
        )
    prob = float(anomaly_prob_threshold)
    idc, datec, targetc = cfg.data.ts_id_col, cfg.data.date_col, cfg.data.target_col
    q_idc, q_datec, q_targetc = (
        quote_bq_ident(idc),
        quote_bq_ident(datec),
        quote_bq_ident(targetc),
    )
    _, unit = _freq(cfg)
    ds_cast = "TIMESTAMP" if unit == "HOUR" else "DATE"
    base_name = base_model_name(model_name)

    if base_name == "timesfm":
        source = source_ref(cfg, dataset)
        snap = _snapshot_clause(snapshot_millis)
        back_steps = cutoff_back_steps if cutoff_back_steps is not None else cfg.data.horizon
        cutoff = _cutoff_expr(cfg, source, back_steps, snapshot_millis=snapshot_millis)
        sfilter = _series_filter(cfg, source, idc, snapshot_millis=snapshot_millis)
        hist_where = [f"{q_datec} <= {cutoff}"]
        target_where = [f"{q_datec} > {cutoff}"]
        if sfilter:
            hist_where.append(sfilter)
            target_where.append(sfilter)
        hist_sql = (
            f"SELECT {q_idc}, {q_datec}, {q_targetc} FROM `{source}`{snap} "
            f"WHERE {' AND '.join(hist_where)}"
        )
        target_sql = (
            f"SELECT {q_idc}, {q_datec}, {q_targetc} FROM `{source}`{snap} "
            f"WHERE {' AND '.join(target_where)}"
        )
        return (
            f"SELECT\n"
            f"  {q_idc} AS ts_id,\n"
            f"  {ds_cast}(time_series_timestamp) AS ds,\n"
            f"  CAST(time_series_data AS FLOAT64) AS y,\n"
            f"  is_anomaly,\n"
            f"  anomaly_probability,\n"
            f"  lower_bound,\n"
            f"  upper_bound\n"
            f"FROM AI.DETECT_ANOMALIES(\n"
            f"  ({hist_sql}),\n"
            f"  ({target_sql}),\n"
            f"  data_col => {quote_sql_string(targetc)},\n"
            f"  timestamp_col => {quote_sql_string(datec)},\n"
            f"  id_cols => [{quote_sql_string(idc)}],\n"
            f"  anomaly_prob_threshold => {prob})\n"
            f"ORDER BY ts_id, ds;"
        )

    if base_name not in _MODEL_TYPE:
        raise ConfigError(
            f"build_detect_anomalies_query supports 'arima_plus' (and its variants) or 'timesfm'; "
            f"got {model_name!r}."
        )
    ref = model_ref(cfg, model_name, registry_of(dataset, registry_dataset), run_id=run_id)
    return (
        f"SELECT\n"
        f"  {q_idc} AS ts_id,\n"
        f"  {ds_cast}({q_datec}) AS ds,\n"
        f"  CAST({q_targetc} AS FLOAT64) AS y,\n"
        f"  is_anomaly,\n"
        f"  anomaly_probability,\n"
        f"  lower_bound,\n"
        f"  upper_bound\n"
        f"FROM ML.DETECT_ANOMALIES(MODEL {ref}, STRUCT({prob} AS anomaly_prob_threshold))\n"
        f"ORDER BY ts_id, ds;"
    )


def build_detect_change_points_query(
    cfg: RunConfig,
    dataset: str = "{dataset}",
    *,
    exclude_gap_edges: bool = True,
    min_gap_steps: int = 1,
    snapshot_millis: int | None = None,
) -> str:
    """Render ``ML.DETECT_CHANGE_POINTS`` with gap-edge detection and optional artifact filtering.

    BigQuery's ``ML.DETECT_CHANGE_POINTS(TABLE, timestamp_col => ..., data_col => ...,
    id_cols => [...])`` returns one row per detected change window (`begin_timestamp`,
    `end_timestamp`, `status`, `metrics.{count, avg, min, max, stddev}`) after internally
    gap-filling missing timestamps. Because internal linear interpolation across a data outage
    manufactures false change windows at the outage boundaries, this query joins each detected
    window against `_gaps` (`DATE_DIFF(...) - 1 >= min_gap_steps`) and annotates
    `gap_edge_missing_steps` and `is_gap_edge`.

    Returns ``ts_id, begin_date, end_date, window_count, window_avg, window_min, window_max,
    window_stddev, gap_edge_missing_steps, is_gap_edge, status``.
    """
    from ...errors import ConfigError

    if isinstance(min_gap_steps, bool) or not isinstance(min_gap_steps, int) or min_gap_steps < 1:
        raise ConfigError(f"min_gap_steps={min_gap_steps!r} must be an integer >= 1.")

    source = source_ref(cfg, dataset)
    idc, datec, targetc = cfg.data.ts_id_col, cfg.data.date_col, cfg.data.target_col
    q_idc, q_datec, q_targetc = (
        quote_bq_ident(idc),
        quote_bq_ident(datec),
        quote_bq_ident(targetc),
    )
    _, unit = _freq(cfg)
    ts_cast = "TIMESTAMP" if unit == "HOUR" else "DATE"
    diff_fn = "TIMESTAMP_DIFF" if unit == "HOUR" else "DATE_DIFF"
    snap = _snapshot_clause(snapshot_millis)
    sfilter = _series_filter(cfg, source, idc, snapshot_millis=snapshot_millis)
    where_clause = f" WHERE {sfilter}" if sfilter else ""
    source_sql = f"SELECT {q_idc}, {q_datec}, {q_targetc} FROM `{source}`{snap}{where_clause}"
    gap_filter = "\nWHERE is_gap_edge = FALSE" if exclude_gap_edges else ""
    return (
        f"WITH _gaps AS (\n"
        f"  SELECT\n"
        f"    {q_idc} AS ts_id,\n"
        f"    {ts_cast}(LAG({q_datec}) OVER (PARTITION BY {q_idc} "
        f"ORDER BY {q_datec})) AS last_before,\n"
        f"    {ts_cast}({q_datec}) AS first_after,\n"
        f"    {diff_fn}(\n"
        f"      {ts_cast}({q_datec}),\n"
        f"      {ts_cast}(LAG({q_datec}) OVER (PARTITION BY {q_idc} ORDER BY {q_datec})),\n"
        f"      {unit}\n"
        f"    ) - 1 AS missing_steps\n"
        f"  FROM `{source}`{snap}{where_clause}\n"
        f"),\n"
        f"_cp AS (\n"
        f"  SELECT\n"
        f"    {q_idc} AS ts_id,\n"
        f"    {ts_cast}(begin_timestamp) AS begin_date,\n"
        f"    {ts_cast}(end_timestamp) AS end_date,\n"
        f"    metrics.count AS window_count,\n"
        f"    metrics.avg AS window_avg,\n"
        f"    metrics.min AS window_min,\n"
        f"    metrics.max AS window_max,\n"
        f"    metrics.stddev AS window_stddev,\n"
        f"    status\n"
        f"  FROM ML.DETECT_CHANGE_POINTS(\n"
        f"    ({source_sql}),\n"
        f"    timestamp_col => {quote_sql_string(datec)},\n"
        f"    data_col => {quote_sql_string(targetc)},\n"
        f"    id_cols => [{quote_sql_string(idc)}])\n"
        f"  WHERE begin_timestamp IS NOT NULL\n"
        f"),\n"
        f"_tagged AS (\n"
        f"  SELECT\n"
        f"    _cp.ts_id,\n"
        f"    _cp.begin_date,\n"
        f"    _cp.end_date,\n"
        f"    _cp.window_count,\n"
        f"    _cp.window_avg,\n"
        f"    _cp.window_min,\n"
        f"    _cp.window_max,\n"
        f"    _cp.window_stddev,\n"
        f"    COALESCE((\n"
        f"      SELECT MAX(_gaps.missing_steps)\n"
        f"      FROM _gaps\n"
        f"      WHERE _gaps.ts_id = _cp.ts_id\n"
        f"        AND _gaps.missing_steps >= {int(min_gap_steps)}\n"
        f"        AND (_gaps.last_before BETWEEN _cp.begin_date AND _cp.end_date\n"
        f"             OR _gaps.first_after BETWEEN _cp.begin_date AND _cp.end_date)\n"
        f"    ), 0) AS gap_edge_missing_steps,\n"
        f"    _cp.status\n"
        f"  FROM _cp\n"
        f"),\n"
        f"_final AS (\n"
        f"  SELECT\n"
        f"    ts_id,\n"
        f"    begin_date,\n"
        f"    end_date,\n"
        f"    window_count,\n"
        f"    window_avg,\n"
        f"    window_min,\n"
        f"    window_max,\n"
        f"    window_stddev,\n"
        f"    gap_edge_missing_steps,\n"
        f"    gap_edge_missing_steps > 0 AS is_gap_edge,\n"
        f"    status\n"
        f"  FROM _tagged\n"
        f")\n"
        f"SELECT * FROM _final{gap_filter}\n"
        f"ORDER BY ts_id, begin_date;"
    )
