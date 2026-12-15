"""Leaderboard, aggregate metric, coverage, arm-comparison, and param BigQuery readers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .params import header_param
from .rows import METRIC_COLUMNS
from .tables import bigquery_client, resolve_settings
from .time_parse import parse_ts as parse_ts

if TYPE_CHECKING:
    from ..settings import Settings


def read_leaderboard(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return the ``v_model_leaderboard`` rows for ``run_id`` — one per (model, ensemble).

    Ordered by the mean decision-metric error (WAPE) ascending so the best model is first; a model
    with no scored metric (NULL) sorts last. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        f"SELECT * FROM `{resolved.registry_table_ref('v_model_leaderboard')}` "
        "WHERE run_id=@run_id ORDER BY mean_wape ASC NULLS LAST"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_leaderboard failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_prediction_counts(
    run_id: str, *, settings: Settings | None = None
) -> dict[str, int]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return ``{model_type: forecast row count}`` for ``run_id`` from ``forecast_predictions``.

    The direct proof that fits produced forecasts (not just metadata): a model whose cells all
    failed writes metadata rows but **zero** predictions, so it still shows on the leaderboard yet
    has a count of 0 here. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        "WITH deduped AS ("
        "SELECT ts_id, model_type, ensemble_id, forecast_date "
        f"FROM `{resolved.registry_table_ref('forecast_predictions')}` "
        "WHERE run_id=@run_id "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, IFNULL(ensemble_id, ''), forecast_date "
        "ORDER BY created_at DESC NULLS LAST) = 1"
        ") "
        "SELECT model_type, COUNT(*) AS n "
        "FROM deduped GROUP BY model_type"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_prediction_counts failed for run {run_id}: {exc}") from exc
    return {str(r["model_type"]): int(r["n"]) for r in rows}


def read_metric_aggregates(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return the full metric panel aggregated across series, per model — the finished-run stats.

    One row per ``(model_type, ensemble_id)``: ``n_series`` (deduped full-fit cells),
    ``mean_fit_seconds``, and for **every** metric in `METRIC_COLUMNS` its cross-series ``mean_``
    plus ``p10_``/``p50_``/``p90_`` (via ``APPROX_QUANTILES``). The aggregation runs server-side so
    it holds at 100k+ series without pulling per-series rows to the client — the review layer reads
    distribution shape from here, falling back to `read_cell_metrics` only for a bounded drill-down.
    The projection is generated from `METRIC_COLUMNS`, so it tracks the one metric source of truth.
    Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    metric_aggs = ", ".join(
        f"AVG({m}) AS mean_{m}, "
        f"APPROX_QUANTILES({m}, 10)[OFFSET(1)] AS p10_{m}, "
        f"APPROX_QUANTILES({m}, 10)[OFFSET(5)] AS p50_{m}, "
        f"APPROX_QUANTILES({m}, 10)[OFFSET(9)] AS p90_{m}"
        for m in METRIC_COLUMNS
    )
    sql = (
        "WITH deduped AS ("
        "  SELECT * FROM `" + resolved.registry_table_ref("forecast_metadata") + "`"
        "  WHERE run_id=@run_id AND fold_id IS NULL"
        "  QUALIFY ROW_NUMBER() OVER ("
        "    PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id"
        "    ORDER BY created_at DESC) = 1"
        ") "
        "SELECT model_type, ensemble_id, ANY_VALUE(compute_engine) AS compute_engine, "
        "COUNT(*) AS n_series, AVG(fit_seconds) AS mean_fit_seconds, " + metric_aggs + " "
        "FROM deduped GROUP BY model_type, ensemble_id"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_metric_aggregates failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_cell_metrics(
    run_id: str, *, limit: int = 20000, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return per-series metric rows for ``run_id`` — the bounded drill-down under the aggregates.

    One deduped full-fit row per ``(ts_id, model_type, ensemble_id)`` carrying ``compute_engine`` /
    ``fit_seconds`` and the whole `METRIC_COLUMNS` panel — the raw material for per-series
    distribution plots and outlier hunts. Capped at ``limit`` rows (a 100k×N run would swamp the
    client and any plot); use `read_metric_aggregates` for the whole-run distribution shape and this
    for a bounded sample or a small run. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    metric_cols = ", ".join(METRIC_COLUMNS)
    sql = (
        "SELECT ts_id, model_type, ensemble_id, compute_engine, fit_seconds, " + metric_cols + " "
        "FROM `" + resolved.registry_table_ref("forecast_metadata") + "` "
        "WHERE run_id=@run_id AND fold_id IS NULL "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id "
        "ORDER BY created_at DESC) = 1 "
        "LIMIT @limit"
    )
    params = [
        bigquery.ScalarQueryParameter("run_id", "STRING", run_id),
        bigquery.ScalarQueryParameter("limit", "INT64", limit),
    ]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_cell_metrics failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_arm_comparison(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Per-model rollup of the point-forecast arm choice and what it was worth.

    One row per ``model_type``: how many of its series shipped the raw arm, how many had that arm
    chosen for them rather than configured, how its band was calibrated, how many series the
    corrected arm beat the raw one on, and the mean/median relative margin over this run's
    ``decision_metric``. ``point_forecast_margin`` is signed the same way for every row — positive
    means the correction helped — so the counts and the average are comparable across models, and
    across series within a model that selected differently under ``point_forecast="auto"``.

    Aggregated server-side for the same reason as `read_metric_aggregates`: at 100k series this is
    the difference between a summary and a download. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        "WITH deduped AS ("
        "  SELECT * FROM `" + resolved.registry_table_ref("forecast_metadata") + "`"
        "  WHERE run_id=@run_id AND fold_id IS NULL AND ensemble_id IS NULL"
        "  QUALIFY ROW_NUMBER() OVER ("
        "    PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id"
        "    ORDER BY created_at DESC) = 1"
        ") "
        "SELECT model_type, "
        "ANY_VALUE(compute_engine) AS compute_engine, "
        # Not ANY_VALUE for the arm: under `point_forecast="auto"` the cells of one model can
        # legitimately disagree, and picking one at random to stand for all of them would report
        # the split as unanimous. The count is the honest summary, and it degrades correctly —
        # a fleetwide arm gives 0 or n_series, which reads as the unanimity it is.
        "COUNTIF(point_forecast_source = 'raw') AS n_raw_arm, "
        "COUNTIF(STARTS_WITH(point_forecast_decision, 'auto')) AS n_auto_decided, "
        "ANY_VALUE(interval_calibration) AS interval_calibration, "
        "COUNT(*) AS n_series, "
        "COUNTIF(point_forecast_margin > 0) AS n_corrected_wins, "
        "COUNTIF(point_forecast_margin IS NOT NULL) AS n_compared, "
        "AVG(point_forecast_margin) AS mean_margin, "
        "APPROX_QUANTILES(point_forecast_margin, 10)[OFFSET(5)] AS median_margin "
        "FROM deduped GROUP BY model_type ORDER BY model_type"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_arm_comparison failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_coverage_by_step(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Achieved interval coverage per model per horizon step, over the whole out-of-fold panel.

    The receipt for the calibrated band, and the one number a fleet average hides: a band can sit
    at nominal on average while step 1 is over-covered and step 28 badly under-covered, which is
    precisely what a horizon-flat band does. ``mean_width`` comes along because coverage alone is
    gameable — an infinitely wide band covers everything.

    Rows with a NULL ``horizon_step`` are excluded rather than pooled — folding them into a
    ``NULL`` bucket would put an unordered bar in the middle of a chart that is otherwise ordered
    by distance. Both engines project the step now, so on a current run the exclusion should catch
    nothing; it stays because runs written before they did are still in the table.
    Raises `RegistryError`.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        "WITH deduped AS ("
        "SELECT model_type, horizon_step, y_true, yhat_lower, yhat_upper "
        "FROM `" + resolved.registry_table_ref("backtest_oof") + "` "
        "WHERE run_id=@run_id AND horizon_step IS NOT NULL AND y_true IS NOT NULL "
        "AND yhat_lower IS NOT NULL AND yhat_upper IS NOT NULL "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, IFNULL(ensemble_id, ''), fold_id, forecast_date "
        "ORDER BY created_at DESC NULLS LAST) = 1"
        ") "
        "SELECT model_type, horizon_step, "
        "COUNT(*) AS n, "
        "AVG(CAST(y_true BETWEEN yhat_lower AND yhat_upper AS INT64)) AS coverage, "
        "AVG(yhat_upper - yhat_lower) AS mean_width "
        "FROM deduped "
        "GROUP BY model_type, horizon_step ORDER BY model_type, horizon_step"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_coverage_by_step failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_backtest_coverage(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return the ``v_backtest_coverage`` rows for ``run_id`` — the panel behind each model's score.

    One row per ``(model_type, ensemble_id, backtest_status, n_folds_achieved, backtest_refit)``, so
    a model with a ragged panel returns several. Ordered so a reader walking the rows sees each
    model's healthiest cohort first. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        f"SELECT * FROM `{resolved.registry_table_ref('v_backtest_coverage')}` "
        "WHERE run_id=@run_id "
        "ORDER BY model_type, ensemble_id NULLS FIRST, n_folds_achieved DESC NULLS LAST"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_backtest_coverage failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_comparable_leaderboard(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return the ``v_model_leaderboard_comparable`` rows — one per (model, ensemble) on ``run_id``.

    The holdout-fold, pooled-WAPE ranking (see `registry.views`), ordered best-first with an
    unscorable model last. Read ``n_series`` alongside the score: rows that disagree on it are not
    yet comparable, whatever the ranking says. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        f"SELECT * FROM `{resolved.registry_table_ref('v_model_leaderboard_comparable')}` "
        "WHERE run_id=@run_id ORDER BY pooled_wape ASC NULLS LAST"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_comparable_leaderboard failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_best_params(
    run_id: str,
    *,
    limit: int = 5000,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O
    """Return deduped full-fit ``forecast_metadata`` rows carrying ``best_params`` for ``run_id``.

    Captures both Optuna hyperparameter tuning winners (on base models) and learned ensemble
    stacking weights (``nnls`` / ``ridge`` / ``xgb`` on ``ensemble_*`` rows). Raises
    `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        "SELECT ts_id, model_type, compute_engine, ensemble_id, "
        "TO_JSON_STRING(best_params) AS best_params, fit_seconds, wape, mae, rmse, mase "
        f"FROM `{resolved.registry_table_ref('forecast_metadata')}` "
        "WHERE run_id=@run_id AND fold_id IS NULL AND best_params IS NOT NULL "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id "
        "ORDER BY created_at DESC NULLS LAST) = 1 "
        "ORDER BY model_type, ts_id LIMIT @limit"
    )
    params = [
        bigquery.ScalarQueryParameter("run_id", "STRING", run_id),
        bigquery.ScalarQueryParameter("limit", "INT64", limit),
    ]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_best_params failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]
