"""Core per-batch ensemble calculation, stacking, scoring, calibration, and write loop."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..ensembler import combine_calculated, fit_learned
from ..errors import get_logger
from ..registry.tables import bigquery_client

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from ..config import RunConfig
    from ..settings import Settings

from .queries import (
    OOF_READ_COLUMNS,
    base_read_sql,
)
from .queries import (
    ready_series as _ready_series,
)

_log = get_logger(__name__)


def run_ensembles(
    cfg: RunConfig, run_id: str, *, settings: Settings, job_id_prefix: str | None = None
) -> None:  # pragma: no cover - GCP I/O, @gcp ensemble smoke
    """Execute + score every requested ensemble for ``run_id`` into the shared registry (barrier).

    A no-op when ``cfg.ensemble.enabled`` is false. Otherwise blends the calculated + learned
    consensuses in pandas, appends their ``ensemble_<s>`` prediction rows via the Storage Write API,
    and scores every ensemble pseudo-model into ``forecast_metadata`` (see the module docstring),
    all stamped with ``ensemble_id = make_ensemble_id(cfg.ensemble)`` so multiple ensemble configs
    coexist under one ``run_id``. Raises on any failure so `main.run` can finalize the shared
    header FAILED — mirroring how an engine error is surfaced. ``settings`` is the orchestrator's
    already-resolved infra (never re-resolved here, so one identity governs the whole run).

    This is the **barrier** trigger: it blends every series in one pass, after all base jobs have
    joined. The **microbatch** counterpart (`run_ensembles_microbatch`) drains series incrementally
    as each one's base set completes; both call the shared per-batch core (`_ensemble_batch`). They
    land identical rows for the *calculated* strategies; the learned ones are re-fit per batch under
    microbatch and so can differ — see `_ensemble_batch`.
    """
    from datetime import UTC, datetime

    from ..errors import get_logger
    from ..registry.ids import make_ensemble_id

    if not cfg.ensemble.enabled:
        return

    log = get_logger(__name__)
    ensemble_id = make_ensemble_id(cfg.ensemble)
    client = bigquery_client(settings.project_id)
    created_at = datetime.now(UTC)
    log.info(
        "ensemble run start (barrier): run_id=%s ensemble_id=%s strategies=%s",
        run_id,
        ensemble_id,
        cfg.ensemble.strategies,
    )
    _ensemble_batch(
        cfg,
        run_id,
        settings=settings,
        client=client,
        ensemble_id=ensemble_id,
        created_at=created_at,
        log=log,
        ts_ids=None,
        job_id_prefix=job_id_prefix,
    )


def run_ensembles_microbatch(
    cfg: RunConfig,
    run_id: str,
    *,
    settings: Settings,
    poll_interval_s: float = 15.0,
    max_polls: int = 960,
    upstream_done: Callable[[], bool] | None = None,
    job_id_prefix: str | None = None,
) -> None:  # pragma: no cover - GCP I/O, @gcp ensemble smoke
    """Execute + score ensembles for ``run_id`` **incrementally, per series as it completes**.

    The microbatch trigger: rather than waiting for every base model on every series (the
    `run_ensembles` barrier), this drains series in ready-batches — a series is *ready* once all
    ``cfg.models`` base models have landed a prediction row for it (`_ready_series`), and each
    ready-batch is blended + scored by the same core as the barrier (`_ensemble_batch` over that
    ts_id subset), so partial consensus output lands progressively and one slow family never blocks
    the series that are already complete. The loop (`_drain_ready`) polls every ``poll_interval_s``
    seconds until ``upstream_done`` reports the base jobs finished *and* no ready series remain
    unprocessed (bounded by ``max_polls`` as a safety stop).

    v1 default: the orchestrator calls this **after** the family join, so ``upstream_done`` defaults
    to "always done" and the loop drains every ready series in a single pass — the streaming
    *semantics* (per-series readiness, incremental writes) with a post-join trigger. Passing an
    ``upstream_done`` that tracks live base-job completion turns it into a consumer that overlaps
    base computation (the concurrent-trigger extension). Raises on any batch failure so `main.run`
    finalizes the header FAILED.
    """
    import time
    from datetime import UTC, datetime

    from ..errors import get_logger
    from ..registry.ids import make_ensemble_id

    if not cfg.ensemble.enabled:
        return

    log = get_logger(__name__)
    ensemble_id = make_ensemble_id(cfg.ensemble)
    client = bigquery_client(settings.project_id)
    created_at = datetime.now(UTC)
    done = upstream_done or (lambda: True)
    log.info(
        "ensemble run start (microbatch): run_id=%s ensemble_id=%s strategies=%s",
        run_id,
        ensemble_id,
        cfg.ensemble.strategies,
    )

    def _process(ts_ids: list[str]) -> None:
        _ensemble_batch(
            cfg,
            run_id,
            settings=settings,
            client=client,
            ensemble_id=ensemble_id,
            created_at=created_at,
            log=log,
            ts_ids=ts_ids,
            job_id_prefix=job_id_prefix,
        )

    processed = _drain_ready(
        ready_fn=lambda: _ready_series(
            cfg, run_id, settings=settings, client=client, job_id_prefix=job_id_prefix
        ),
        process_fn=_process,
        done_fn=done,
        sleep_fn=lambda: time.sleep(poll_interval_s),
        max_polls=max_polls,
    )
    log.info(
        "ensemble run done (microbatch): run_id=%s ensemble_id=%s series_drained=%d",
        run_id,
        ensemble_id,
        len(processed),
    )


def _drain_ready(
    *,
    ready_fn: Callable[[], set[str]],
    process_fn: Callable[[list[str]], None],
    done_fn: Callable[[], bool],
    sleep_fn: Callable[[], None],
    max_polls: int,
) -> set[str]:
    """Drive incremental per-series draining until upstream is done and nothing new is ready (pure).

    Each poll takes the currently-ready series (`ready_fn`) minus those already processed; if any
    are new, they're handed to ``process_fn`` (in sorted order, for determinism) and marked done. If
    none are new *and* ``done_fn`` reports upstream finished, the drain is complete; if none are new
    but upstream is still running, it waits (``sleep_fn``) and polls again. ``max_polls`` bounds the
    loop so a stuck upstream can't spin forever. All I/O is injected, so this is unit-testable with
    plain callables. Returns the set of series processed.
    """
    processed: set[str] = set()
    for _ in range(max_polls):
        pending = sorted(ready_fn() - processed)
        if pending:
            process_fn(pending)
            processed.update(pending)
        elif done_fn():
            break
        else:
            sleep_fn()
    return processed


def _ensemble_batch(
    cfg: RunConfig,
    run_id: str,
    *,
    settings: Settings,
    client: Any,
    ensemble_id: str,
    created_at: Any,
    log: Any,
    ts_ids: list[str] | None,
    job_id_prefix: str | None = None,
) -> None:  # pragma: no cover - GCP I/O, @gcp ensemble smoke
    """Blend + score the ensembles for one batch of series (``ts_ids=None`` = every series).

    The shared core behind both triggers: reads the batch's base predictions / OOF / decision-metric
    rows (filtered to ``ts_ids`` when given), blends the calculated + learned consensuses in pandas,
    appends the ``ensemble_<s>`` prediction rows via the Storage Write API, and scores each
    pseudo-model into ``forecast_metadata`` — identical logic whether the caller passes one ready
    series (microbatch) or all of them (barrier).

    **Identical logic is not identical numbers, and the difference is confined to the learned
    strategies.** The calculated ones (``mean``, ``median``, ``inverse_error``) are per-series
    (`ensembler._inverse_error_weight_matrix` estimates ``inverse_error`` weights per series), so
    partitioning the series changes nothing. The learned ones are not: `fit_learned` below trains on
    whatever OOF this call was handed, so microbatch fits ``nnls``/``ridge``/``xgb`` **once per
    ready-batch on that batch's series**, while barrier fits once over all of them. Different
    training sample, different weights (see `docs/validation.md`).

    Neither answer is wrong, but the microbatch one depends on how series happened to batch, which
    depends on job timing — so it is not reproducible the way the rest of a run is. This docstring
    makes the distinction explicit so callers do not assume the two triggers are interchangeable for
    stacking.
    """

    from google.cloud import bigquery

    from ..backtest import training_window
    from ..engines import bigquery_engine
    from ..engines.bigquery_sql import build_history_query
    from ..ensembler import (
        calibrate_ensemble_predictions,
        combine_oof,
        ensemble_oof_bounds_from_arrays,
    )
    from ..metrics import compute_metrics
    from ..registry.artifacts import upload_artifact_bytes
    from ..registry.header import merge_header_telemetry
    from ..registry.rows import assemble_ensemble_oof_rows, stamp_ensemble_prediction_rows
    from ..registry.write_api import META_SPEC as _META_SPEC
    from ..registry.write_api import OOF_SPEC as _OOF_SPEC
    from ..registry.write_api import PRED_SPEC as _PRED_SPEC
    from ..seasonality import seasonal_period
    from ..worker import rollup_metrics

    # Every table read here (forecast_predictions / backtest_oof / forecast_metadata) is a registry
    # table — the ensemble reads run outputs, never the source panel.
    dataset = settings.registry_dataset_ref

    ts_filter = "" if ts_ids is None else " AND ts_id IN UNNEST(@ts_ids)"

    def _query(sql: str) -> Any:
        params: list[Any] = [bigquery.ScalarQueryParameter("run_id", "STRING", run_id)]
        if ts_ids is not None:
            params.append(bigquery.ArrayQueryParameter("ts_ids", "STRING", ts_ids))
        job_config = bigquery.QueryJobConfig(query_parameters=params)
        return client.query(sql, job_config=job_config, job_id_prefix=job_id_prefix).result()

    models = list(cfg.models)
    model_list = ", ".join(f"'{m}'" for m in models)
    metric = cfg.backtest.decision_metric
    base_pred_sql = base_read_sql(
        dataset,
        "forecast_predictions",
        "ts_id, model_type, forecast_date, yhat, yhat_lower, yhat_upper",
        model_list,
        ts_filter,
        # The base models' rows carry a NULL `ensemble_id`, and the `model_type IN (...)` filter
        # already excludes the ensemble's own; the grain is still partitioned on it so a future
        # caller that widens the model list cannot collapse two ensembles into one row.
        dedupe_by="run_id, ts_id, model_type, ensemble_id, forecast_date",
    )
    oof_sql = base_read_sql(
        dataset,
        "backtest_oof",
        ", ".join(OOF_READ_COLUMNS),
        model_list,
        ts_filter,
        dedupe_by="run_id, ts_id, model_type, ensemble_id, fold_id, forecast_date",
    )
    metric_sql = base_read_sql(
        dataset,
        "forecast_metadata",
        # `backtest_refit` rides along on the read the decision metric already needs, so the
        # ensemble can say how its members were scored without a fourth query — see
        # `ensemble_refit_mode`.
        f"ts_id, model_type, backtest_refit, {metric}",
        model_list,
        ts_filter,
        extra=" AND fold_id IS NULL",
        # `fold_id` stays in the grain even though `extra` pins it to NULL: the partition describes
        # the table's cell identity, and a read that changes its filter should not silently change
        # what counts as a duplicate.
        dedupe_by="run_id, ts_id, model_type, ensemble_id, fold_id",
    )
    base_df = _query(base_pred_sql).to_dataframe()
    oof_df = _query(oof_sql).to_dataframe()
    metric_df = _query(metric_sql).to_dataframe()

    # A single Write-API append of every ensemble prediction row (calculated + learned). Both
    # blenders are pure and config-only, so every run-scoped column is stamped afterwards, in the
    # one call below — see `stamp_ensemble_prediction_rows` for why that is not two inline loops.
    pred_rows: list[dict[str, Any]] = []

    # 1. Calculated ensembles — blend the base predictions in pandas (Write API, not DML).
    pred_rows.extend(
        {**row, "quantiles": None} for row in combine_calculated(base_df, cfg, metric_df, oof_df)
    )

    # 2. Learned ensembles — fit on the OOF, apply the weights in pandas, append prediction rows.
    artifact_uris: dict[str, str] = {}
    learned_weights, artifacts, learned_basis = fit_learned(oof_df, cfg)
    for strategy, wmap in learned_weights.items():
        pred_rows.extend(_apply_weights(base_df, wmap, run_id, strategy))
        artifact_uris[strategy] = upload_artifact_bytes(
            artifacts[strategy],
            f"ensemble_{ensemble_id}_{strategy}.pkl",
            run_id,
            settings.artifact_root,
        )

    ens_oof = combine_oof(oof_df, cfg, learned_weights) if not oof_df.empty else pd.DataFrame()
    pred_rows = calibrate_ensemble_predictions(pred_rows, ens_oof, cfg)

    from ..simplex import enforce_simplex_closure, has_simplex_models

    if has_simplex_models(cfg, cfg.models):
        if pred_rows:
            closed_pred_df = enforce_simplex_closure(
                pd.DataFrame(pred_rows),
                simplex_sum=cfg.features.simplex_sum,
                ts_id_col="ts_id",
                date_col="forecast_date",
            )
            pred_rows = [
                {
                    **{str(k): v for k, v in r.items()},
                    "yhat_lower": None
                    if r.get("yhat_lower") is None
                    or (isinstance(r.get("yhat_lower"), float) and np.isnan(r["yhat_lower"]))
                    else float(r["yhat_lower"]),
                    "yhat_upper": None
                    if r.get("yhat_upper") is None
                    or (isinstance(r.get("yhat_upper"), float) and np.isnan(r["yhat_upper"]))
                    else float(r["yhat_upper"]),
                }
                for r in closed_pred_df.to_dict(orient="records")
            ]
        if not ens_oof.empty:
            ens_oof = enforce_simplex_closure(
                ens_oof,
                simplex_sum=cfg.features.simplex_sum,
                ts_id_col="ts_id",
                date_col="forecast_date",
            )

    cached_history: pd.DataFrame | None = None
    if ts_ids is None and (
        cfg.hierarchy.cross_temporal
        or cfg.hierarchy.reconcile_temporal
        or "cross_temporal_mint" in cfg.hierarchy.reconciliation_methods
    ):
        cached_history = _query(build_history_query(cfg, dataset)).to_dataframe()
        hier_cols = {col for level in cfg.hierarchy.levels for col in level}
        hist_cfg = cfg.model_copy(
            update={
                "data": cfg.data.model_copy(
                    update={"ts_id_col": "ts_id", "date_col": "ds", "target_col": "y"}
                )
            }
        )
        if (
            cfg.hierarchy.enabled
            and cached_history is not None
            and not cached_history.empty
            and hier_cols
            and hier_cols.issubset(cached_history.columns)
        ):
            from ..reconciliation import build_hierarchy, reconcile_oof
            from ..temporal_reconciliation import reconcile_cross_temporal

            cached_history, hier_spec = build_hierarchy(cached_history, hist_cfg)
            if pred_rows:
                ct_ens_preds = reconcile_cross_temporal(
                    pd.DataFrame(pred_rows),
                    hier_spec,
                    history_df=cached_history,
                    oof_df=ens_oof if not ens_oof.empty else None,
                    cfg=hist_cfg,
                    method="cross_temporal_mint",
                    middle_level=cfg.hierarchy.middle_level,
                    stamp_method=False,
                    return_aggregations=False,
                    date_col="forecast_date",
                    ts_id_col="ts_id",
                    target_col="y",
                )
                if not (isinstance(ct_ens_preds, pd.DataFrame)):
                    raise TypeError("Expected isinstance(ct_ens_preds, pd.DataFrame)")
                pred_rows = [
                    {
                        **{str(k): v for k, v in r.items()},
                        "yhat_lower": None
                        if r.get("yhat_lower") is None
                        or (isinstance(r.get("yhat_lower"), float) and np.isnan(r["yhat_lower"]))
                        else float(r["yhat_lower"]),
                        "yhat_upper": None
                        if r.get("yhat_upper") is None
                        or (isinstance(r.get("yhat_upper"), float) and np.isnan(r["yhat_upper"]))
                        else float(r["yhat_upper"]),
                    }
                    for r in ct_ens_preds.to_dict(orient="records")
                ]
            if not ens_oof.empty:
                ens_oof = reconcile_oof(
                    ens_oof,
                    hier_spec,
                    "cross_temporal_mint",
                    cfg=hist_cfg,
                    history_df=cached_history,
                    middle_level=cfg.hierarchy.middle_level,
                    ts_id_col="ts_id",
                    target_col="y",
                    stamp_method=False,
                )
        elif (
            not cfg.hierarchy.enabled
            and cfg.hierarchy.reconcile_temporal
            and cached_history is not None
            and not cached_history.empty
        ):
            from ..temporal_reconciliation import reconcile_temporal_forecasts

            t_method = next(
                (m for m in cfg.hierarchy.reconciliation_methods if m != "cross_temporal_mint"),
                "mint_shrink",
            )
            if pred_rows:
                t_ens_preds = reconcile_temporal_forecasts(
                    pd.DataFrame(pred_rows),
                    history_df=cached_history,
                    oof_df=ens_oof if not ens_oof.empty else None,
                    cfg=hist_cfg,
                    method=t_method,
                    stamp_method=False,
                    return_aggregations=False,
                    date_col="forecast_date",
                    ts_id_col="ts_id",
                    target_col="y",
                )
                if not (isinstance(t_ens_preds, pd.DataFrame)):
                    raise TypeError("Expected isinstance(t_ens_preds, pd.DataFrame)")
                pred_rows = [
                    {
                        **{str(k): v for k, v in r.items()},
                        "yhat_lower": None
                        if r.get("yhat_lower") is None
                        or (isinstance(r.get("yhat_lower"), float) and np.isnan(r["yhat_lower"]))
                        else float(r["yhat_lower"]),
                        "yhat_upper": None
                        if r.get("yhat_upper") is None
                        or (isinstance(r.get("yhat_upper"), float) and np.isnan(r["yhat_upper"]))
                        else float(r["yhat_upper"]),
                    }
                    for r in t_ens_preds.to_dict(orient="records")
                ]
            if not ens_oof.empty:
                fold_col = "fold_id" if "fold_id" in ens_oof.columns else "cutoff_date"
                oof_parts: list[pd.DataFrame] = []
                for _fkey, fold_slice in ens_oof.groupby(fold_col, sort=True):
                    fold_hist = cached_history
                    if "cutoff_date" in fold_slice.columns and "ds" in cached_history.columns:
                        c_val = fold_slice["cutoff_date"].iloc[0]
                        sub_h = cached_history[
                            pd.to_datetime(cached_history["ds"]) <= pd.Timestamp(c_val)
                        ]
                        if not sub_h.empty:
                            fold_hist = sub_h
                    rec_fold = reconcile_temporal_forecasts(
                        fold_slice,
                        history_df=fold_hist,
                        cfg=hist_cfg,
                        horizon=int(fold_slice.groupby(["model_type", "ts_id"]).size().max()),
                        method=t_method,
                        stamp_method=False,
                        return_aggregations=False,
                        date_col="forecast_date",
                        ts_id_col="ts_id",
                        target_col="y",
                    )
                    if not (isinstance(rec_fold, pd.DataFrame)):
                        raise TypeError("Expected isinstance(rec_fold, pd.DataFrame)")
                    oof_parts.append(rec_fold)
                if oof_parts:
                    ens_oof = pd.concat(oof_parts, ignore_index=True)

    stamp_ensemble_prediction_rows(
        pred_rows, run_id=run_id, ensemble_id=ensemble_id, created_at=created_at
    )
    if pred_rows:
        bigquery_engine._append_rows(settings, "forecast_predictions", _PRED_SPEC, pred_rows)
    log.info(
        "ensemble predictions appended: run_id=%s ensemble_id=%s rows=%d strategies=%s",
        run_id,
        ensemble_id,
        len(pred_rows),
        cfg.ensemble.strategies,
    )

    # 3. Score every ensemble_* pseudo-model into forecast_metadata (fold_id=NULL).
    if oof_df.empty:
        log.warning("ensemble scoring: backtest_oof empty for run_id=%s — nothing to score", run_id)
        return
    if ens_oof.empty:
        log.warning("ensemble scoring: no ensemble OOF produced for run_id=%s", run_id)
        return

    # Persist the blended OOF before scoring it. The metrics panel below is a summary; these are the
    # rows it summarizes, and they are what `v_model_leaderboard_comparable` pools over — an
    # ensemble that only ever wrote its panel is missing from every comparison computed from
    # `backtest_oof`, which is not the same as ranking badly in one.
    oof_rows = assemble_ensemble_oof_rows(ens_oof, run_id, ensemble_id, created_at)
    bigquery_engine._append_rows(settings, "backtest_oof", _OOF_SPEC, oof_rows)
    log.info(
        "ensemble OOF appended: run_id=%s ensemble_id=%s rows=%d",
        run_id,
        ensemble_id,
        len(oof_rows),
    )

    period = seasonal_period(cfg.data.freq)
    raw_cutoffs = (
        sorted({str(c) for c in ens_oof["cutoff_date"].dropna().unique()})
        if "cutoff_date" in ens_oof.columns
        else []
    )
    scales_by_id_cutoff: dict[tuple[str, str], tuple[float, float, float]] = {}
    use_sql_scales = (
        not cfg.hierarchy.enabled
        and cfg.backtest.scheme != "sliding"
        and 0 < len(raw_cutoffs) <= 5
        and int(ens_oof["ts_id"].nunique()) >= 2000
    )
    if use_sql_scales:
        from ..engines.bigquery_names import source_ref
        from ..engines.bigquery_sql import series_filter, snapshot_clause

        source = source_ref(cfg, dataset)
        idc, datec, targetc = cfg.data.ts_id_col, cfg.data.date_col, cfg.data.target_col
        snap = snapshot_clause(cfg.data.snapshot_millis)
        sfilter = series_filter(cfg, source, idc, snapshot_millis=cfg.data.snapshot_millis)
        dm_expr = (
            f"ABS(CAST({targetc} AS FLOAT64) - LAG(CAST({targetc} AS FLOAT64), {period}) "
            f"OVER (PARTITION BY {idc} ORDER BY {datec}))"
            if period is not None and period >= 1
            else "CAST(NULL AS FLOAT64)"
        )
        for c_str in raw_cutoffs:
            where_parts = [f"DATE({datec}) <= DATE('{c_str}')"]
            if sfilter:
                where_parts.append(sfilter)
            if ts_ids is not None:
                where_parts.append(f"CAST({idc} AS STRING) IN UNNEST(@ts_ids)")
            scale_sql = (
                "WITH diffs AS (\n"
                f"  SELECT CAST({idc} AS STRING) AS ts_id,\n"
                f"    ABS(CAST({targetc} AS FLOAT64) - LAG(CAST({targetc} AS FLOAT64), 1) "
                f"OVER (PARTITION BY {idc} ORDER BY {datec})) AS d1,\n"
                f"    POW(CAST({targetc} AS FLOAT64) - LAG(CAST({targetc} AS FLOAT64), 1) "
                f"OVER (PARTITION BY {idc} ORDER BY {datec}), 2) AS d1_sq,\n"
                f"    {dm_expr} AS dm\n"
                f"  FROM `{source}`{snap}\n"
                f"  WHERE {' AND '.join(where_parts)}\n"
                ")\n"
                "SELECT ts_id, AVG(d1) AS s1, SQRT(AVG(d1_sq)) AS s2, AVG(dm) AS sm\n"
                "FROM diffs\n"
                "GROUP BY ts_id"
            )
            scale_df = _query(scale_sql).to_dataframe()
            for tid, s1, s2, sm in zip(
                scale_df["ts_id"].tolist(),
                scale_df["s1"].tolist(),
                scale_df["s2"].tolist(),
                scale_df["sm"].tolist(),
                strict=True,
            ):
                scales_by_id_cutoff[(str(tid), c_str)] = (
                    0.0 if s1 is None or s1 != s1 else float(s1),
                    0.0 if s2 is None or s2 != s2 else float(s2),
                    0.0 if sm is None or sm != sm else float(sm),
                )
        hist_by_id = {}
    else:
        # y_train (for MASE/RMSSE scale) is per-series history; the base OOF has no in-sample
        # rows, so read the full series history once, matching the natives' history read. The
        # dates come with it because the scale denominator is the *fold's* training window,
        # not the whole series — see `backtest.training_window`.
        if cached_history is not None:
            history = cached_history
        else:
            history = _query(build_history_query(cfg, dataset)).to_dataframe()
            if cfg.hierarchy.enabled and not history.empty:
                hier_cols = {col for level in cfg.hierarchy.levels for col in level}
                if hier_cols and hier_cols.issubset(history.columns):
                    from ..reconciliation import build_hierarchy

                    hist_cfg = cfg.model_copy(
                        update={
                            "data": cfg.data.model_copy(
                                update={"ts_id_col": "ts_id", "date_col": "ds", "target_col": "y"}
                            )
                        }
                    )
                    history, _ = build_hierarchy(history, hist_cfg)
        if not history.empty:
            ds_all = pd.to_datetime(history["ds"]).to_numpy()
            y_all = history["y"].to_numpy()
            hist_by_id = {
                tid: (ds_all[idx], y_all[idx])
                for tid, idx in history.groupby("ts_id", sort=False).indices.items()
            }
        else:
            hist_by_id = {}

    # Per-series list of how each base model was actually backtested, for `ensemble_refit_mode`.
    refit_mode_by_id: dict[str, str | None] = {}
    if not metric_df.empty:
        refit_col = metric_df["backtest_refit"].tolist()
        for tid, idx in metric_df.groupby("ts_id", sort=False).indices.items():
            refit_mode_by_id[str(tid)] = ensemble_refit_mode([refit_col[i] for i in idx])

    scoring_by_strategy: dict[str, str | None] = {
        s: ensemble_scoring_basis(s, oof_df, cfg, learned_basis) for s in cfg.ensemble.strategies
    }

    from ..registry.ids import canonical_config

    canonical_cfg = canonical_config(cfg)
    ens_oof_sorted = ens_oof.sort_values(
        ["model_type", "ts_id", "fold_id", "forecast_date"],
        kind="mergesort",
        ignore_index=True,
    )
    oof_y_true = pd.to_numeric(ens_oof_sorted["y_true"], errors="coerce").to_numpy(dtype=float)
    oof_yhat = pd.to_numeric(ens_oof_sorted["yhat"], errors="coerce").to_numpy(dtype=float)
    oof_resid = oof_y_true - oof_yhat
    oof_folds = ens_oof_sorted["fold_id"].to_numpy()
    oof_cutoffs = (
        ens_oof_sorted["cutoff_date"].tolist() if "cutoff_date" in ens_oof_sorted.columns else None
    )
    y_train_cache: dict[tuple[Any, Any], np.ndarray | None] = {}

    meta_rows: list[dict[str, Any]] = []
    for key, c_idx_raw in ens_oof_sorted.groupby(
        ["model_type", "ts_id"], sort=True
    ).indices.items():
        model_type, ts_id = key if isinstance(key, tuple) else (str(key), "")
        c_idx = np.asarray(c_idx_raw, dtype=np.intp)
        # Score per fold, then roll up (NaN-ignoring mean) — identical to the base-model path
        # (worker.rollup_metrics), so ensemble and base metrics are computed the same way.
        hist = hist_by_id.get(ts_id)
        c_y_true = oof_y_true[c_idx]
        c_yhat = oof_yhat[c_idx]
        c_resid = oof_resid[c_idx]
        c_folds = oof_folds[c_idx]
        fold_panels: list[dict[str, float]] = []
        for _fold in pd.unique(c_folds):
            f_mask = c_folds == _fold
            cutoff = None
            if oof_cutoffs is not None:
                f_rows = c_idx[f_mask]
                valid_c = [
                    oof_cutoffs[int(r)]
                    for r in f_rows
                    if oof_cutoffs[int(r)] is not None
                    and oof_cutoffs[int(r)] == oof_cutoffs[int(r)]
                ]
                if valid_c:
                    cutoff = min(valid_c)
            lo, hi = ensemble_oof_bounds_from_arrays(c_yhat, c_resid, f_mask, cfg)
            if use_sql_scales:
                f_panel = compute_metrics(
                    c_y_true[f_mask],
                    c_yhat[f_mask],
                    lower=lo,
                    upper=hi,
                    y_train=None,
                    seasonal_period=period,
                )
                s_tuple = scales_by_id_cutoff.get((str(ts_id), str(cutoff)))
                if s_tuple is not None:
                    s1, s2, sm = s_tuple
                    if s1 > 0.0:
                        f_panel["mase"] = f_panel["mae"] / s1
                    if s2 > 0.0:
                        f_panel["rmsse"] = f_panel["rmse"] / s2
                        f_panel["msse"] = f_panel["mse"] / (s2 * s2)
                    if sm > 0.0:
                        f_panel["mase_seasonal"] = f_panel["mae"] / sm
                        f_panel["msis"] = f_panel["interval_score"] / sm
                fold_panels.append(f_panel)
            else:
                if hist is None:
                    y_tr = None
                else:
                    cache_key = (ts_id, cutoff)
                    if cache_key in y_train_cache:
                        y_tr = y_train_cache[cache_key]
                    else:
                        y_tr = training_window(hist[0], hist[1], cutoff, cfg)
                        y_train_cache[cache_key] = y_tr
                fold_panels.append(
                    compute_metrics(
                        c_y_true[f_mask],
                        c_yhat[f_mask],
                        lower=lo,
                        upper=hi,
                        y_train=y_tr,
                        seasonal_period=period,
                    )
                )
        strategy = str(model_type).removeprefix("ensemble_")
        if strategy not in scoring_by_strategy:
            scoring_by_strategy[strategy] = ensemble_scoring_basis(
                strategy, oof_df, cfg, learned_basis
            )
        meta_rows.append(
            _ensemble_meta_row(
                run_id=run_id,
                ts_id=str(ts_id),
                model_type=str(model_type),
                panel=rollup_metrics(fold_panels),
                ensemble_id=ensemble_id,
                weights=learned_weights.get(strategy),
                artifact_uri=artifact_uris.get(strategy),
                created_at=created_at,
                cfg=cfg,
                ensemble_scoring=scoring_by_strategy[strategy],
                backtest_refit=refit_mode_by_id.get(str(ts_id)),
                _canonical=canonical_cfg,
            )
        )
    bigquery_engine._append_rows(settings, "forecast_metadata", _META_SPEC, meta_rows)
    # The run-level counterpart of the per-row `ensemble_scoring`, next to `$.scoring.hpo` that
    # `main.run` writes. Best-effort: the rows are already written and they carry the same answer
    # per strategy, so a failed merge costs legibility, not evidence.
    claim = run_ensemble_scoring(row["ensemble_scoring"] for row in meta_rows)
    if claim is not None:
        try:
            merge_header_telemetry(run_id, {"scoring.ensemble": claim}, settings=settings)
        except Exception as exc:  # noqa: BLE001 - telemetry is never worth failing a run over
            log.warning("ensemble scoring telemetry not recorded for %s: %s", run_id, exc)
    log.info(
        "ensemble run done: run_id=%s ensemble_id=%s scored=%d models=%s",
        run_id,
        ensemble_id,
        len(meta_rows),
        sorted(ens_oof["model_type"].unique()),
    )


def run_ensemble_scoring(bases: Iterable[str | None]) -> str | None:
    """Roll the per-strategy scoring bases up into one claim for the run (pure).

    ``None`` when nothing in the run fit anything — a mean/median-only ensemble has no fold to
    reserve, so there is no claim to make and the header stays quiet rather than saying "holdout"
    about a fit that never happened. Otherwise the **weakest** answer wins: one strategy that fell
    back to ``in_sample`` makes the run's ensemble metrics partly in-sample, and a header that
    reported the best case would be exactly the reassurance this column exists to withhold.
    """
    seen = {b for b in bases if b is not None}
    if not seen:
        return None
    return "in_sample" if "in_sample" in seen else "holdout"


def ensemble_refit_mode(modes: Iterable[str | None]) -> str | None:
    """How this ensemble's *members* were scored, rolled up into one answer (pure)."""
    seen = {m for m in modes if m is not None}
    if not seen:
        return None
    return seen.pop() if len(seen) == 1 else "mixed"


def ensemble_scoring_basis(
    strategy: str, oof_df: pd.DataFrame, cfg: RunConfig, learned_basis: str
) -> str | None:
    """Whether this strategy's metrics were earned with the newest fold held out (pure)."""
    from ..config import LEARNED_STRATEGIES
    from ..ensembler import inner_fold_mask

    if strategy in LEARNED_STRATEGIES:
        return learned_basis
    if strategy in ("inverse_error", "champion", "horizon_specialist"):
        return inner_fold_mask(oof_df, cfg)[1]
    if cfg.ensemble.top_k is not None or cfg.ensemble.parsimony_margin > 0.0:
        return inner_fold_mask(oof_df, cfg)[1]
    return None


def _ensemble_meta_row(
    *,
    run_id: str,
    ts_id: str,
    model_type: str,
    panel: dict[str, float],
    ensemble_id: str,
    weights: dict[str, float] | None,
    artifact_uri: str | None,
    created_at: Any,
    cfg: RunConfig,
    ensemble_scoring: str | None,
    backtest_refit: str | None,
    _canonical: str | None = None,
) -> dict[str, Any]:
    """Assemble one ``forecast_metadata`` row for an ``ensemble_<strategy>`` pseudo-model (pure).

    The third independent producer of ``forecast_metadata`` rows, alongside `registry.rows`'s
    Python-worker path and `engines.bigquery_engine._meta_row`. `write_api._encode_rows` walks the
    column spec rather than the row, so a key here that ``_META_SPEC`` does not name is dropped in
    silence — which is why this is a function with its own offline assertion rather than a literal
    inside the GCP body.

    ``weights`` is the fitted weight map for a *learned* strategy and ``None`` for a calculated one
    (mean/median/inverse_error have no fitted parameters); the distinction is what ``best_params``
    and ``model_artifact`` record. An empty-but-present weight map still serializes, so a strategy
    that legitimately fitted to nothing is distinguishable from one that never fitted at all.
    """
    import json

    from ..metrics import METRIC_NAMES
    from ..registry.ids import make_model_hash
    from ..registry.rows import as_float as _as_float

    return {
        "run_id": run_id,
        "ts_id": ts_id,
        "model_type": model_type,
        "compute_engine": "ensemble",
        "model_hash": make_model_hash(run_id, ts_id, model_type, cfg, _canonical=_canonical),
        "ensemble_id": ensemble_id,
        "fold_id": None,
        # Through `_as_float` like every other metric write: an unscored or non-finite metric is
        # NULL, never NaN. See `bigquery_engine._meta_row` for what the raw passthrough cost.
        **{name: _as_float(panel[name]) for name in METRIC_NAMES},
        "fit_seconds": None,
        "best_params": None if weights is None else json.dumps(weights, sort_keys=True),
        "model_artifact": artifact_uri,
        "created_at": created_at,
        # Same reasoning as the native row: a blend that failed produces no row, so an ensemble row
        # that exists is an "ok" one, and saying so keeps `WHERE cell_status = 'ok'` honest across
        # every engine. The two error columns stay NULL — there is no ensemble error row to fill.
        "cell_status": "ok",
        "error_class": None,
        "error_detail": None,
        # Whether the metrics above were earned with the newest fold kept out of whatever this
        # strategy fitted. NULL where the strategy fits nothing — see `ensemble_scoring_basis`.
        "ensemble_scoring": ensemble_scoring,
        # Inherited from the members this series' blend was built from — see `ensemble_refit_mode`.
        "backtest_refit": backtest_refit,
        # No ensemble control arm exists to compare against: `ensembler.combine_oof` blends the
        # primary arm's ``yhat`` and never reads ``yhat_stale``, so there is no blind blend whose
        # loss this could be the difference from. NULL is the honest answer, not zero.
        "staleness_gap": None,
    }


def _apply_weights(
    base_df: pd.DataFrame,
    wmap: dict[str, float],
    run_id: str,
    strategy: str,
) -> list[dict[str, Any]]:
    """Blend base predictions by learned weights → ``ensemble_<strategy>`` prediction rows (pure).

    ``base_df`` is long-format ``(ts_id, model_type, forecast_date, yhat, yhat_lower, yhat_upper)``.
    For each ``(ts_id, forecast_date)`` the weighted mean is taken over **whichever base models are
    present**, with the weights renormalized to sum to 1 over that present subset — so a date where
    only some base models forecast (the disjoint Spark-future / native-held-out case) still yields a
    well-defined blend rather than a NULL. Rows where no weighted base model is present, or the
    present weights sum to zero, are dropped. Pure (no GCP) so it is unit-tested offline."""
    model_type = f"ensemble_{strategy}"
    rows: list[dict[str, Any]] = []
    if base_df.empty:
        return rows
    models = [m for m in wmap if m in set(base_df["model_type"].unique())]
    if not models:
        return rows
    weights = np.array([wmap[m] for m in models], dtype=float)

    def _blend(value_col: str) -> Any:
        wide = base_df.pivot_table(
            index=["ts_id", "forecast_date"], columns="model_type", values=value_col
        ).reindex(columns=models)
        vals = wide.to_numpy(dtype=float)
        present = ~np.isnan(vals)
        wrow = present * weights  # zero out absent models per row
        denom = wrow.sum(axis=1)
        num = np.nansum(np.where(present, vals, 0.0) * weights, axis=1)
        blended = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), np.nan)
        return wide.index, blended

    index, yhat = _blend("yhat")
    _, lower = _blend("yhat_lower")
    _, upper = _blend("yhat_upper")
    for (ts_id, forecast_date), yh, lo, up in zip(index, yhat, lower, upper, strict=True):
        if np.isnan(yh):
            continue
        rows.append(
            {
                "run_id": run_id,
                "ts_id": ts_id,
                "model_type": model_type,
                "compute_engine": "ensemble",
                "forecast_date": forecast_date,
                "yhat": float(yh),
                "yhat_lower": None if np.isnan(lo) else float(lo),
                "yhat_upper": None if np.isnan(up) else float(up),
                "quantiles": None,
            }
        )
    return rows


drain_ready = _drain_ready
ensemble_batch = _ensemble_batch
ensemble_meta_row = _ensemble_meta_row
apply_weights = _apply_weights
