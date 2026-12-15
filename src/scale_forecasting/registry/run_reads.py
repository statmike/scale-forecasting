"""Run header, config, recent-runs, progress, and cell-timing BigQuery readers."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from .params import header_param
from .tables import bigquery_client, resolve_settings
from .time_parse import parse_ts as parse_ts

if TYPE_CHECKING:
    from ..settings import Settings


RECENT_RUNS_COLUMNS: tuple[str, ...] = (
    "run_id",
    "created_at",
    "status",
    "python_runtime",
    "n_series",
    "n_models",
    "backtest_on",
    "runtime_seconds",
    "n_jobs",
    "longest_job_seconds",
    "jobs_seconds",
    "jobs_span_seconds",
    "overhead_seconds",
    "overhead_fraction",
    "dcu_milli_seconds",
)


def read_run_summary(
    run_id: str, *, settings: Settings | None = None
) -> dict[str, Any] | None:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return the ``v_run_summary`` row for ``run_id`` (status + scaling/efficiency), or ``None``.

    The view already keeps one row per run (latest header wins), so this is a single-row lookup —
    the run-level answer to "how did this run go, and how efficiently?". Raises `RegistryError` on
    failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = f"SELECT * FROM `{resolved.registry_table_ref('v_run_summary')}` WHERE run_id=@run_id"
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_run_summary failed for run {run_id}: {exc}") from exc
    return dict(rows[0]) if rows else None


def read_cell_groups(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """The per-cell outcome of ``run_id``, grouped to the shape the repair classifier reads.

    `retry_policy.classify_cell` looks at exactly four per-cell facts — did the cell write metadata,
    did it write predictions, what is its ``cell_status``, what is its ``error_class`` — so cells
    that agree on all four are guaranteed the same verdict. This groups by that tuple and returns
    one row per distinct combination with an ``n_cells`` weight and an ``example_ts_id``: a
    hundred-thousand-cell run comes back as a few dozen rows with nothing the classifier can use
    thrown away.

    Ensemble rows are excluded on both sides — an ensemble is calculated from cells rather than
    being one, and it is not resubmittable at this grain. Metadata is deduped latest-write-wins per
    cell, the same rule the serving views apply, so a re-run's second attempt is what gets
    classified. Note the shape only covers cells that wrote *something*: a cell whose job died
    before reaching it has no row here at all and must be derived as expected-minus-observed
    against the run's snapshot-pinned source. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    meta_ref = resolved.registry_table_ref("forecast_metadata")
    pred_ref = resolved.registry_table_ref("forecast_predictions")
    sql = (
        "WITH meta AS ("
        "SELECT ts_id, model_type, cell_status, error_class "
        f"FROM `{meta_ref}` "
        "WHERE run_id=@run_id AND fold_id IS NULL AND ensemble_id IS NULL "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id "
        "ORDER BY created_at DESC) = 1"
        "), preds AS ("
        "SELECT DISTINCT ts_id, model_type "
        f"FROM `{pred_ref}` "
        "WHERE run_id=@run_id AND ensemble_id IS NULL"
        ") "
        "SELECT m.model_type AS model_type, m.cell_status AS cell_status, "
        "m.error_class AS error_class, p.ts_id IS NOT NULL AS has_predictions, "
        "COUNT(*) AS n_cells, MIN(m.ts_id) AS example_ts_id "
        "FROM meta m LEFT JOIN preds p ON p.ts_id=m.ts_id AND p.model_type=m.model_type "
        "GROUP BY 1, 2, 3, 4 ORDER BY 1, 2, 3, 4"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_cell_groups failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_cell_timing(
    run_id: str, *, limit: int = 5000, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return per-cell wall-clock brackets for ``run_id`` — the fine grain under the per-job trace.

    Reads ``forecast_metadata`` directly (no view — this is a fine-grained, bounded read, not a
    curated roll-up): one row per full-fit cell (``fold_id IS NULL``) that recorded a wall-clock
    bracket (``cell_started_at IS NOT NULL`` — older rows predate the trace columns, so skipped),
    carrying ``ts_id`` / ``model_type`` / ``compute_engine`` / ``worker_id`` and the
    ``cell_started_at`` / ``cell_ended_at`` stamps. Writes are append-only + at-least-once, so it
    collapses to one row per cell (latest write wins) with the same grain as ``v_model_leaderboard``
    before returning. Ordered by ``cell_started_at`` and capped at ``limit`` rows (a 100k-cell run
    would swamp a trace plot; the cap keeps the read bounded — the per-job trace stays the
    whole-run view). Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        "SELECT ts_id, model_type, compute_engine, worker_id, cell_started_at, cell_ended_at "
        f"FROM `{resolved.registry_table_ref('forecast_metadata')}` "
        "WHERE run_id=@run_id AND fold_id IS NULL AND cell_started_at IS NOT NULL "
        "QUALIFY ROW_NUMBER() OVER ("
        "PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id "
        "ORDER BY created_at DESC) = 1 "
        "ORDER BY cell_started_at LIMIT @limit"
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
        raise RegistryError(f"read_cell_timing failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_run_config(
    run_id: str, *, settings: Settings | None = None
) -> dict[str, Any] | None:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return the validated ``raw_config`` a run landed under, as a dict — or ``None`` if never run.

    Reads the latest ``run_registry`` header's ``raw_config`` JSON column for ``run_id`` (the config
    *is* the experiment record). The review layer rebuilds a `config.RunConfig` from this to recover
    the run's plan — models per family, decision metric, ensemble strategies — so a monitor keyed on
    a bare ``run_id`` knows the *expected* work, not just what has landed. ``TO_JSON_STRING`` +
    ``json.loads`` sidesteps the client's native-JSON decoding so the shape is a plain dict. Raises
    `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        f"SELECT TO_JSON_STRING(raw_config) AS raw_config "
        f"FROM `{resolved.registry_table_ref('run_registry')}` "
        "WHERE run_id=@run_id ORDER BY created_at DESC LIMIT 1"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_run_config failed for run {run_id}: {exc}") from exc
    if not rows or rows[0]["raw_config"] is None:
        return None
    return json.loads(rows[0]["raw_config"])


def read_progress(
    run_id: str, *, settings: Settings | None = None
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Return per-model landed-cell counts + mean fit time for ``run_id`` — the live-progress read.

    One row per ``(model_type, ensemble_id)`` with ``n_cells_done`` (deduped full-fit cells that
    have landed) and ``mean_fit_seconds``. Deliberately light (COUNT + AVG, no quantiles) so a
    monitor can poll it cheaply while a run is in flight, at any scale. Progress is coarse-grained:
    cells land when a job's ``write_cells`` runs (often at job end), so counts step up per job
    rather than ticking per series — pair with the per-job status from `read_run_jobs` for the live
    picture. Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    sql = (
        "WITH deduped AS ("
        "  SELECT * FROM `" + resolved.registry_table_ref("forecast_metadata") + "`"
        "  WHERE run_id=@run_id AND fold_id IS NULL"
        "  QUALIFY ROW_NUMBER() OVER ("
        "    PARTITION BY run_id, ts_id, model_type, fold_id, ensemble_id"
        "    ORDER BY created_at DESC) = 1"
        ") "
        "SELECT model_type, ensemble_id, "
        "COUNT(*) AS n_cells_done, AVG(fit_seconds) AS mean_fit_seconds "
        "FROM deduped GROUP BY model_type, ensemble_id"
    )
    params = [header_param("run_id", run_id)]
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_progress failed for run {run_id}: {exc}") from exc
    return [dict(r) for r in rows]


def read_recent_runs(
    *,
    limit: int = 25,
    status: str | None = None,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:  # pragma: no cover - GCP I/O
    """Return the most recent ``v_run_summary`` rows in this registry, newest ``created_at`` first.

    Optionally filters by ``status`` (e.g. ``"COMPLETED"``). Raises `RegistryError` on failure.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    where_clause = " WHERE status=@status" if status is not None else ""
    sql = (
        f"SELECT {', '.join(RECENT_RUNS_COLUMNS)} "
        f"FROM `{resolved.registry_table_ref('v_run_summary')}`"
        f"{where_clause} "
        "ORDER BY created_at DESC NULLS LAST LIMIT @limit"
    )
    params: list[Any] = [bigquery.ScalarQueryParameter("limit", "INT64", max(1, limit))]
    if status is not None:
        params.append(bigquery.ScalarQueryParameter("status", "STRING", status))
    client = bigquery_client(resolved.project_id)
    try:
        rows = list(
            client.query(sql, job_config=bigquery.QueryJobConfig(query_parameters=params)).result()
        )
    except Exception as exc:  # re-raised with context
        raise RegistryError(f"read_recent_runs failed: {exc}") from exc
    return [dict(r) for r in rows]
