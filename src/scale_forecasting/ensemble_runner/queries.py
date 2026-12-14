"""BigQuery OOF/prediction read SQL, ready-series query, and cross-run copy SQL."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..config import RunConfig
    from ..settings import Settings


OOF_READ_COLUMNS: tuple[str, ...] = (
    "ts_id",
    "model_type",
    "fold_id",
    "cutoff_date",
    "forecast_date",
    # Read only so it can be carried back out: the blended rows are written into `backtest_oof`
    # beside the base rows, and a per-horizon read that finds it NULL on the ensembles reports on
    # the base models only. Nothing in the blend itself joins or aggregates on it.
    "horizon_step",
    "y_true",
    "yhat",
)


def base_read_sql(
    dataset: str,
    table: str,
    columns: str,
    model_list: str = "",
    ts_filter: str = "",
    extra: str = "",
    dedupe_by: str = "",
) -> str:
    """One run-, model- and series-scoped SELECT over a registry table (pure).

    All three reads this module makes share a shape, and the ``model_type IN (...)`` clause is the
    part that has to be in every one of them. Two of the tables read here — ``forecast_predictions``
    and now ``backtest_oof`` — hold *the ensemble's own rows* beside the base models', so a read
    that omits the filter blends consensuses of consensuses on any second pass over a run: a
    microbatch drain, a ``--force`` re-ensemble, a standalone re-score. Building the clause in one
    place is what stops that from being a thing to remember at each call site.

    ``extra`` is for a clause only one read needs (``forecast_metadata`` wants the full-fit rows
    only); ``ts_filter`` is the microbatch's ``AND ts_id IN UNNEST(@ts_ids)``, empty for a barrier.

    ``dedupe_by`` names the cell grain of the table, and turns the read into "one row per cell,
    newest write wins" via ``QUALIFY ROW_NUMBER() … ORDER BY created_at DESC NULLS LAST``. Three
    things downstream need this and none of them fail loudly without it:
    `ensembler.combine_calculated` pivots with ``pivot_table``, whose default ``aggfunc`` is
    ``mean``, so a duplicated base row is silently *averaged* with itself — harmless for two
    identical copies, wrong the moment a repair re-fit one of them. ``_inverse_error_run_weights``
    takes an ungrouped mean of the decision metric, so a model with duplicate metadata rows is
    weighted by an average of its attempts. And the blended OOF is appended back into
    ``backtest_oof``, so a duplicate on the way in becomes a duplicate on the way out.

    ``NULLS LAST`` is the part that matters for old data: ``created_at`` has only had a writer on
    these two tables since P10, so every row from before it is NULL, and a NULL must lose to any
    real timestamp rather than sorting first and winning permanently.
    """
    _ = model_list  # Bound strictly via BigQuery ArrayQueryParameter(@models).
    qualify = (
        ""
        if not dedupe_by
        else (
            f"\nQUALIFY ROW_NUMBER() OVER ("
            f"\n  PARTITION BY {dedupe_by}"
            f"\n  ORDER BY created_at DESC NULLS LAST"
            f"\n) = 1"
        )
    )
    return (
        f"SELECT {columns}\n"
        f"FROM `{dataset}.{table}`\n"
        f"WHERE run_id = @run_id AND model_type IN UNNEST(@models){extra}{ts_filter}{qualify}"
    )


def _ready_series(
    cfg: RunConfig,
    run_id: str,
    *,
    settings: Settings,
    client: Any,
    job_id_prefix: str | None = None,
) -> set[str]:  # pragma: no cover - GCP I/O, @gcp ensemble smoke
    """The ``ts_id``s whose full base-model set has landed a prediction for ``run_id``.

    A series is ready to ensemble once every ``cfg.models`` base model has appended at least one
    ``forecast_predictions`` row for it — counted with ``COUNT(DISTINCT model_type)`` against the
    configured model count. This is the microbatch readiness signal (the registry is the completion
    source of truth; no separate event bus).
    """
    from google.cloud import bigquery

    dataset = settings.registry_dataset_ref
    models = list(cfg.models)
    sql = (
        "SELECT ts_id\n"
        f"FROM `{dataset}.forecast_predictions`\n"
        "WHERE run_id = @run_id AND model_type IN UNNEST(@models)\n"
        "GROUP BY ts_id\n"
        "HAVING COUNT(DISTINCT model_type) = @n_models"
    )
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("run_id", "STRING", run_id),
            bigquery.ArrayQueryParameter("models", "STRING", models),
            bigquery.ScalarQueryParameter("n_models", "INT64", len(models)),
        ]
    )
    rows = client.query(sql, job_config=job_config, job_id_prefix=job_id_prefix).result()
    return {str(r["ts_id"]) for r in rows}


def cross_run_copy_sql(
    dataset: str,
    table: str,
    model_list: str = "",
    dedupe_by: str = "",
) -> str:
    """Build an idempotent SQL ``INSERT INTO ... SELECT * REPLACE`` statement that consolidates
    deduplicated base-model rows from ``@source_run_ids`` into ``@target_run_id`` (pure).

    Only base-model rows (``ensemble_id IS NULL``) matching ``@models`` are copied, deduplicated
    across ``@source_run_ids`` with newest ``created_at`` winning per ``dedupe_by`` grain. Any
    ``(ts_id, model_type)`` cell already present under ``@target_run_id`` is skipped via ``NOT
    EXISTS`` so re-running cross-run ensembling with additional strategies never duplicates base
    rows.
    """
    _ = model_list  # Bound strictly via BigQuery ArrayQueryParameter(@models).
    return (
        f"INSERT INTO `{dataset}.{table}`\n"
        f"SELECT * REPLACE (@target_run_id AS run_id, @created_at AS created_at)\n"
        f"FROM `{dataset}.{table}` AS src\n"
        f"WHERE src.run_id IN UNNEST(@source_run_ids)\n"
        f"  AND src.model_type IN UNNEST(@models)\n"
        f"  AND src.ensemble_id IS NULL\n"
        f"  AND NOT EXISTS (\n"
        f"    SELECT 1 FROM `{dataset}.{table}` AS existing\n"
        f"    WHERE existing.run_id = @target_run_id\n"
        f"      AND existing.ts_id = src.ts_id\n"
        f"      AND existing.model_type = src.model_type\n"
        f"      AND existing.ensemble_id IS NULL\n"
        f"  )\n"
        f"QUALIFY ROW_NUMBER() OVER (\n"
        f"  PARTITION BY {dedupe_by}\n"
        f"  ORDER BY src.created_at DESC NULLS LAST\n"
        f") = 1"
    )


ready_series = _ready_series
