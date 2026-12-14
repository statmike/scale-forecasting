"""SDK explain, variant matrix, best-params, and job-trace frame builders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..config import RunConfig, estimate_workload

if TYPE_CHECKING:
    import pandas as pd

from .contracts import TRACE_COLUMNS as _TRACE_COLUMNS


def build_explain_frame(cfg: RunConfig) -> pd.DataFrame:
    """Build a per-family execution plan ``DataFrame`` for ``cfg`` — pure, offline, no GCP.

    One row per node in `dag.plan_dag` (each active model family plus the downstream ``ensemble``
    node when enabled), summarizing ``run_id``, ``family``, ``job_key``, ``runtime``,
    ``machine_type``, ``workers``, ``hardware``, ``gpu_type``, ``models``, ``training_modes``,
    ``n_series``, ``n_folds``, ``expected_cells``, ``covariates``, and ``depends_on``.
    """
    import pandas as pd

    from ..dag import dag_nodes, plan_dag
    from ..models import get_model

    run_dag = plan_dag(cfg)
    nodes = dag_nodes(run_dag)
    jobs_by_fam = {j.family: j for j in run_dag.jobs}
    workload = estimate_workload(cfg)

    cov_parts: list[str] = []
    if cfg.features.known_future_covariates:
        cov_parts.append(f"future({len(cfg.features.known_future_covariates)})")
    if cfg.features.past_covariates:
        cov_parts.append(f"past({len(cfg.features.past_covariates)})")
    if cfg.features.static_covariates:
        cov_parts.append(f"static({len(cfg.features.static_covariates)})")
    cov_summary = ", ".join(cov_parts) if cov_parts else "none"

    records: list[dict[str, Any]] = []
    for node in nodes:
        fjob = jobs_by_fam.get(node.family)
        comp = fjob.compute if fjob is not None else None
        # The three branches bind these to different shapes — SQL nodes have no machine; a family
        # node's shape may be unresolved (``None``) until the submitter sizes it.
        modes_str: str
        machine_type: str | None
        workers: int | None
        if node.family == "ensemble":
            models_str = ", ".join(f"ensemble_{s}" for s in cfg.ensemble.strategies)
            modes_str = cfg.compute.ensemble.mode
            n_cells = (
                workload.n_series * len(cfg.ensemble.strategies)
                if workload.n_series is not None
                else None
            )
            machine_type = "sql"
            workers = 1
        elif node.family == "native":
            models_str = ", ".join(node.models)
            modes_str = ", ".join(f"{m}:local" for m in node.models)
            n_cells = (
                workload.n_series * len(node.models) if workload.n_series is not None else None
            )
            machine_type = "sql"
            workers = 1
        else:
            from ..features import resolve_model_variant

            models_str = ", ".join(node.models)
            modes_list: list[str] = []
            for m in node.models:
                m_cls = get_model(m)
                default_mode = "global" if m_cls.family == "automl" else "local"
                variant = resolve_model_variant(cfg, m)
                m_mode = str(variant.training_mode or default_mode)
                modes_list.append(f"{m}:{m_mode}")
            modes_str = ", ".join(modes_list)
            n_cells = (
                workload.n_series * len(node.models) if workload.n_series is not None else None
            )
            machine_type = comp.machine_type if comp is not None else "auto"
            workers = comp.workers if comp is not None else 1
            if (
                comp is not None
                and comp.workers is not None
                and (comp.runtime == "vertex" or (comp.runtime == "gke" and comp.gke_mode == "job"))
            ):
                from ..engines.vertex_engine import effective_worker_count

                workers = effective_worker_count(
                    cfg,
                    node.models,
                    comp.workers,
                    n_series=workload.n_series,
                )

        records.append(
            {
                "run_id": run_dag.run_id,
                "family": node.family,
                "job_key": node.job_key,
                "runtime": node.runtime,
                "machine_type": machine_type,
                "workers": workers,
                "hardware": node.hardware or "sql",
                "gpu_type": node.gpu_type,
                "models": models_str,
                "training_modes": modes_str,
                "n_series": workload.n_series,
                "n_folds": workload.n_folds,
                "expected_cells": n_cells,
                "covariates": cov_summary,
                "depends_on": ", ".join(node.depends_on) if node.depends_on else "",
            }
        )
    return pd.DataFrame.from_records(records)


def build_variant_matrix_frame(cfg: RunConfig) -> pd.DataFrame:
    """Build a per-variant taxonomy and spec-hash ``DataFrame`` for ``cfg`` — pure, offline."""
    import pandas as pd

    from ..features import resolve_model_variant
    from ..registry.ids import make_model_spec_hash

    cols = [
        "model_type",
        "base_model",
        "variant_tag",
        "family",
        "scope_capability",
        "training_mode",
        "cov_profile",
        "is_univariate",
        "covariates_used",
        "model_spec_hash",
    ]
    records: list[dict[str, Any]] = []
    for m in cfg.models:
        spec = resolve_model_variant(cfg, m)
        records.append(
            {
                "model_type": m,
                "base_model": spec.base_model,
                "variant_tag": spec.variant_tag,
                "family": str(spec.model_cls.family),
                "scope_capability": spec.scope_capability,
                "training_mode": spec.training_mode,
                "cov_profile": spec.cov_profile,
                "is_univariate": spec.is_univariate,
                "covariates_used": ", ".join(spec.covariates_used),
                "model_spec_hash": make_model_spec_hash(m, cfg),
            }
        )
    return pd.DataFrame.from_records(records, columns=cols)


def build_best_params_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Unpack ``read_best_params`` rows (with JSON ``best_params``) into a tidy ``DataFrame``
    (pure, offline).
    """
    import json

    import pandas as pd

    cols = [
        "ts_id",
        "model_type",
        "compute_engine",
        "is_ensemble",
        "best_params_json",
        "best_params",
        "fit_seconds",
        "wape",
        "mae",
        "rmse",
        "mase",
    ]
    if not rows:
        return pd.DataFrame(columns=cols)
    records: list[dict[str, Any]] = []
    for r in rows:
        raw_bp = r.get("best_params")
        parsed: Any = None
        if isinstance(raw_bp, str) and raw_bp:
            try:
                parsed = json.loads(raw_bp)
            except ValueError:
                parsed = raw_bp
        elif isinstance(raw_bp, dict):
            parsed = raw_bp
        records.append(
            {
                "ts_id": str(r.get("ts_id") or ""),
                "model_type": str(r.get("model_type") or ""),
                "compute_engine": r.get("compute_engine"),
                "is_ensemble": r.get("ensemble_id") is not None,
                "best_params_json": (
                    json.dumps(parsed, sort_keys=True) if isinstance(parsed, dict) else str(raw_bp)
                ),
                "best_params": parsed,
                "fit_seconds": r.get("fit_seconds"),
                "wape": r.get("wape"),
                "mae": r.get("mae"),
                "rmse": r.get("rmse"),
                "mase": r.get("mase"),
            }
        )
    return pd.DataFrame.from_records(records, columns=cols)


def _duration_s(start: Any, end: Any, fallback: Any) -> float | None:
    """Seconds between two timestamps, or ``fallback`` when the pair can't yield a span."""
    if start is not None and end is not None:
        return (end - start).total_seconds()
    return float(fallback) if fallback is not None else None


def build_trace_frame(
    job_rows: list[dict[str, Any]], cell_rows: list[dict[str, Any]]
) -> pd.DataFrame:
    """Stack per-job and per-cell timing rows into one long-form trace frame — pure, no I/O.

    ``job_rows`` are ``v_run_jobs`` rows (see `registry.jobs.read_run_jobs`) and ``cell_rows`` are
    per-cell timing rows (see `registry.reads.read_cell_timing`); this is the pure assembly step
    `Forecaster.trace` calls after reading them, split out so it unit-tests without GCP. Each input
    row becomes one span record with the shared `_TRACE_COLUMNS` schema: a job lands on its
    ``family`` lane, a cell on its ``worker_id`` lane, so a plot can show the DAG over the workers
    that ran it. Rows without a start stamp are dropped (nothing to place on a timeline); a row with
    a start but no end (a job that never recorded completion) keeps a zero-width span at its start.
    Returns an empty frame carrying the columns when both inputs are empty.
    """
    import pandas as pd

    records: list[dict[str, Any]] = []
    for r in job_rows:
        start = r.get("started_at")
        if start is None:
            continue
        end = r.get("ended_at")
        records.append(
            {
                "kind": "job",
                "lane": r.get("family") or "",
                "label": r.get("family") or r.get("job_id") or "",
                "start": start,
                "end": end if end is not None else start,
                "duration_s": _duration_s(start, end, r.get("runtime_seconds")),
                "status": r.get("status"),
                "runtime": r.get("runtime"),
                "model_type": None,
                "ts_id": None,
            }
        )
    for r in cell_rows:
        start = r.get("cell_started_at")
        if start is None:
            continue
        end = r.get("cell_ended_at")
        model_type = r.get("model_type")
        ts_id = r.get("ts_id")
        records.append(
            {
                "kind": "cell",
                "lane": r.get("worker_id") or "",
                "label": f"{model_type}:{ts_id}",
                "start": start,
                "end": end if end is not None else start,
                "duration_s": _duration_s(start, end, None),
                "status": None,
                "runtime": r.get("compute_engine"),
                "model_type": model_type,
                "ts_id": ts_id,
            }
        )
    return pd.DataFrame.from_records(records, columns=list(_TRACE_COLUMNS))


def plot_trace(frame: pd.DataFrame, *, ax: Any = None, title: str = "run trace") -> Any:
    """Render a `build_trace_frame` frame as a Gantt/waterfall and return the matplotlib ``Axes``.

    A convenience over the frame (the frame is the real deliverable): one horizontal bar per span,
    lanes stacked on the y-axis (jobs and cells kept apart so a ``family`` job and a ``worker_id``
    cell never share a track), colored by ``kind`` (job vs cell). Pass an existing ``ax`` to compose
    into a larger figure, or let it create one. matplotlib imports lazily here so it never touches
    the near-instant ``import scale_forecasting`` path. An empty frame renders an empty titled axes
    rather than raising.
    """
    from ..errors import require_extra

    require_extra("notebook", purpose="Plotting")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 6))
    ax.set_title(title if not frame.empty else f"{title} (no timed rows)")
    if frame.empty:
        return ax

    lane_keys = list(dict.fromkeys(zip(frame["kind"], frame["lane"], strict=True)))
    colors = {"job": "#4C72B0", "cell": "#DD8452"}
    for y, (kind, lane) in enumerate(lane_keys):
        grp = frame[(frame["kind"] == kind) & (frame["lane"] == lane)]
        spans = [
            (mdates.date2num(row.start), mdates.date2num(row.end) - mdates.date2num(row.start))
            for row in grp.itertuples(index=False)
        ]
        ax.broken_barh(spans, (y - 0.4, 0.8), facecolors=colors.get(kind, "#999999"))
    ax.set_yticks(range(len(lane_keys)))
    ax.set_yticklabels([f"{kind}:{lane}" for kind, lane in lane_keys])
    ax.xaxis_date()
    ax.set_xlabel("wall-clock time")
    return ax


duration_s = _duration_s
