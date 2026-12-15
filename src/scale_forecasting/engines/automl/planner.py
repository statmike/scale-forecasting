"""AutoML constants, column specs, panel preparation, and plan resolution."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ...errors import EngineError, get_logger
from ...features import (
    effective_config_for_model,
)
from ...models import get_model
from ...registry.tables import bigquery_client

if TYPE_CHECKING:
    from ...config import RunConfig
    from ...settings import Settings
from collections.abc import Mapping
from types import MappingProxyType

_log = get_logger(__name__)

_SPLIT_COL = "sf_split"


def _future_dates(last_date: pd.Timestamp, horizon: int, freq: str) -> pd.DatetimeIndex:
    """Return ``horizon`` future dates after ``last_date`` at ``freq`` (pure)."""
    return pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:].as_unit("ns")


# Map scale-forecasting pandas/DataConfig frequencies to Vertex AI data_granularity_(unit, count).
_GRANULARITY_MAP: Mapping[str, tuple[str, int]] = MappingProxyType(
    {
        "D": ("day", 1),
        "W": ("week", 1),
        "W-SUN": ("week", 1),
        "W-MON": ("week", 1),
        "M": ("month", 1),
        "ME": ("month", 1),
        "MS": ("month", 1),
        "Q": ("month", 3),
        "QE": ("month", 3),
        "QS": ("month", 3),
        "Y": ("year", 1),
        "YE": ("year", 1),
        "YS": ("year", 1),
        "H": ("hour", 1),
        "h": ("hour", 1),
        "T": ("minute", 1),
        "min": ("minute", 1),
    }
)

_VERTEX_ACCELERATOR_MAP: Mapping[str, str] = MappingProxyType(
    {
        "T4": "NVIDIA_TESLA_T4",
        "L4": "NVIDIA_L4",
        "A100": "NVIDIA_TESLA_A100",
        "A100_80GB": "NVIDIA_A100_80GB",
    }
)


@dataclass(frozen=True)
class AutoMLModelPlan:
    """Resolved execution plan for one Vertex AI AutoML / Tabular Workflow model."""

    model_type: str
    automl_mode: str
    root_dir: str
    context_window: int
    horizon: int
    data_granularity_unit: str
    data_granularity_count: int
    optimization_objective: str
    train_budget_milli_node_hours: int
    quantiles: list[float]
    enable_explainability: bool
    stage_1_tuning_result_artifact_uri: str | None
    reuse_tuning_from_run_id: str | None
    max_num_trials: int
    trainer_service_account: str | None
    evaluation_dataflow_machine_type: str
    evaluation_dataflow_starting_num_workers: int
    evaluation_dataflow_max_num_workers: int
    evaluation_batch_predict_machine_type: str
    evaluation_batch_predict_starting_replica_count: int
    evaluation_batch_predict_max_replica_count: int
    stage_1_tuner_worker_pool_specs_override: list[dict[str, Any]] | None
    stage_2_trainer_worker_pool_specs_override: list[dict[str, Any]] | None
    column_specs: list[dict[str, str]]
    time_series_attribute_columns: list[str]
    available_at_forecast_columns: list[str]
    unavailable_at_forecast_columns: list[str]
    extra_params: dict[str, Any] = field(default_factory=dict)


def map_freq_to_granularity(freq: str) -> tuple[str, int]:
    """Map a pandas frequency string (`cfg.data.freq`) to Vertex AI `(unit, count)` (pure)."""
    if freq in _GRANULARITY_MAP:
        return _GRANULARITY_MAP[freq]
    upper = freq.upper()
    if upper in _GRANULARITY_MAP:
        return _GRANULARITY_MAP[upper]
    if upper.startswith("W"):
        return ("week", 1)
    if upper.startswith(("M", "BM")):
        return ("month", 1)
    if upper.startswith("Q"):
        return ("month", 3)
    if upper.startswith(("Y", "A")):
        return ("year", 1)
    if upper.startswith("H"):
        return ("hour", 1)
    return ("day", 1)


def resolve_quantiles(intervals: list[float], authored_quantiles: Any = None) -> list[float]:
    """Resolve the quantile list (max 5, including 0.5) for quantile objectives (pure)."""
    if isinstance(authored_quantiles, list) and authored_quantiles:
        qs = sorted({round(float(q), 4) for q in authored_quantiles} | {0.5})
        return qs[:5]
    q_set: set[float] = {0.5}
    for level in intervals:
        alpha = (1.0 - float(level)) / 2.0
        q_set.add(round(alpha, 4))
        q_set.add(round(1.0 - alpha, 4))
    return sorted(q_set)[:5]


def build_automl_column_specs(
    cfg: RunConfig, panel_df: pd.DataFrame
) -> tuple[list[dict[str, str]], list[str], list[str], list[str]]:
    """Classify panel columns into Vertex AI Forecasting covariate lists and transform specs (pure).

    Returns ``(column_specs, time_series_attribute_columns, available_at_forecast_columns,
    unavailable_at_forecast_columns)``.
    """
    ts_id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col

    present_cols = set(panel_df.columns)
    static_cols = [c for c in cfg.features.static_covariates if c in present_cols]
    future_cols = [c for c in cfg.features.future_covariates if c in present_cols]
    past_cols = [c for c in cfg.features.past_covariates if c in present_cols]

    # Engineered calendar/Fourier features are deterministic functions of timestamp and therefore
    # known in advance at forecast time.
    reserved = {ts_id_col, date_col, target_col, _SPLIT_COL} | set(static_cols) | set(past_cols)
    engineered_future = [
        c
        for c in panel_df.columns
        if c not in reserved and c not in future_cols and (c.startswith(("cal_", "sin_", "cos_")))
    ]

    time_series_attribute_columns = list(dict.fromkeys(static_cols))
    available_at_forecast_columns = list(
        dict.fromkeys([date_col, *future_cols, *engineered_future])
    )
    unavailable_at_forecast_columns = list(dict.fromkeys([target_col, *past_cols]))

    all_feature_cols = list(
        dict.fromkeys(
            [
                *time_series_attribute_columns,
                *available_at_forecast_columns,
                *unavailable_at_forecast_columns,
            ]
        )
    )
    column_specs: list[dict[str, str]] = []
    for col in all_feature_cols:
        if col == date_col:
            dtype = "timestamp"
        elif col == target_col or pd.api.types.is_numeric_dtype(panel_df[col]):
            dtype = "numeric"
        else:
            dtype = "categorical"
        column_specs.append({"column_name": col, "data_type": dtype})

    return (
        column_specs,
        time_series_attribute_columns,
        available_at_forecast_columns,
        unavailable_at_forecast_columns,
    )


def prepare_training_panel(
    panel_df: pd.DataFrame,
    cfg: RunConfig,
    *,
    horizon: int | None = None,
    train_end_by_series: dict[str, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Prepare the BigQuery training table DataFrame with deterministic ``sf_split`` (pure).

    Slices each series to ``<= train_end_by_series[ts_id]`` when provided (backtest fold), sorts
    chronologically, and assigns ``TRAIN``, ``VALIDATE``, and ``TEST`` splits per series so Vertex
    AI Tabular Workflow's ``predefined_split_key`` receives a leak-free temporal split.
    """
    ts_id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col
    eff_horizon = horizon or cfg.data.horizon

    df = panel_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").astype(float)
    df = df.sort_values([ts_id_col, date_col], kind="mergesort").reset_index(drop=True)

    frames: list[pd.DataFrame] = []
    for ts_id, grp in df.groupby(ts_id_col, sort=False):
        sub = grp
        if train_end_by_series is not None and str(ts_id) in train_end_by_series:
            cutoff = pd.Timestamp(train_end_by_series[str(ts_id)])
            sub = sub[sub[date_col] <= cutoff]
        sub = sub.dropna(subset=[target_col]).copy()
        n = len(sub)
        if n == 0:
            continue
        # Ensure VALIDATE and TEST each hold at least `min(eff_horizon, max(1, n // 5))` rows while
        # TRAIN holds at least 60% of the series history.
        eval_win = min(eff_horizon, max(1, n // 5))
        if n >= 3:
            test_start = n - eval_win
            val_start = max(1, test_start - eval_win)
            splits = (
                ["TRAIN"] * val_start
                + ["VALIDATE"] * (test_start - val_start)
                + ["TEST"] * (n - test_start)
            )
        else:
            splits = ["TRAIN"] * n
        sub[_SPLIT_COL] = splits
        frames.append(sub)

    if not frames:
        raise EngineError("prepare_training_panel produced 0 rows across all series")
    out = pd.concat(frames, ignore_index=True)
    out[ts_id_col] = out[ts_id_col].astype(str)
    for col in out.columns:
        if col not in (ts_id_col, date_col, _SPLIT_COL) and pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out


def prepare_inference_panel(
    panel_df: pd.DataFrame,
    cfg: RunConfig,
    *,
    context_window: int,
    horizon: int,
    origin_by_series: dict[str, pd.Timestamp] | None = None,
    future_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the Vertex AI ``BatchPredictionJob`` input table (context + future NULL-target rows).

    Vertex AI Forecasting ``BatchPredictionJob`` requires each series to include its historical
    context rows leading up to the forecast origin followed immediately by ``horizon`` future rows
    where ``target_col`` is ``NULL`` (`NaN`) and ``available_at_forecast_columns`` (timestamp +
    future covariates) are populated.
    """
    ts_id_col = cfg.data.ts_id_col
    date_col = cfg.data.date_col
    target_col = cfg.data.target_col

    df = panel_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce").astype(float)
    df = df.sort_values([ts_id_col, date_col], kind="mergesort").reset_index(drop=True)

    future_lookup: dict[str, pd.DataFrame] = {}
    if future_df is not None and not future_df.empty:
        fdf = future_df.copy()
        fdf[date_col] = pd.to_datetime(fdf[date_col])
        for tid, fgrp in fdf.groupby(ts_id_col, sort=False):
            future_lookup[str(tid)] = fgrp.sort_values(date_col, kind="mergesort")

    static_cols = [c for c in cfg.features.static_covariates if c in df.columns]
    future_cols = [c for c in cfg.features.future_covariates if c in df.columns]
    past_cols = [c for c in cfg.features.past_covariates if c in df.columns]

    keep_context = max(context_window, horizon * 2, 10)
    frames: list[pd.DataFrame] = []

    for ts_id, grp in df.groupby(ts_id_col, sort=False):
        tid = str(ts_id)
        if origin_by_series is not None and tid in origin_by_series:
            origin = pd.Timestamp(origin_by_series[tid])
            hist = (
                grp[grp[date_col] <= origin].dropna(subset=[target_col]).tail(keep_context).copy()
            )
            held_out = grp[grp[date_col] > origin].head(horizon).copy()
        else:
            hist = grp.dropna(subset=[target_col]).tail(keep_context).copy()
            held_out = pd.DataFrame()

        if hist.empty:
            continue

        last_date = pd.Timestamp(hist[date_col].iloc[-1])
        fut_dates = _future_dates(last_date, horizon, cfg.data.freq)

        fut = pd.DataFrame({ts_id_col: [tid] * horizon, date_col: fut_dates})
        fut[target_col] = np.nan

        # Populate static covariates from the last historical row.
        for scol in static_cols:
            fut[scol] = hist[scol].iloc[-1]

        # Populate future covariates from future_df, held-out fold rows, or forward-fill.
        for fcol in future_cols:
            if tid in future_lookup and fcol in future_lookup[tid].columns:
                merged = pd.merge(
                    fut[[date_col]],
                    future_lookup[tid][[date_col, fcol]].drop_duplicates(subset=[date_col]),
                    on=date_col,
                    how="left",
                )
                fut[fcol] = merged[fcol].ffill().bfill().fillna(hist[fcol].iloc[-1]).to_numpy()
            elif not held_out.empty and fcol in held_out.columns:
                merged = pd.merge(
                    fut[[date_col]],
                    held_out[[date_col, fcol]].drop_duplicates(subset=[date_col]),
                    on=date_col,
                    how="left",
                )
                fut[fcol] = merged[fcol].ffill().bfill().fillna(hist[fcol].iloc[-1]).to_numpy()
            else:
                fut[fcol] = hist[fcol].iloc[-1]

        # Past covariates are unavailable in the future horizon -> NULL.
        for pcol in past_cols:
            fut[pcol] = np.nan

        combined = pd.concat([hist, fut], ignore_index=True)
        if _SPLIT_COL in combined.columns:
            combined = combined.drop(columns=[_SPLIT_COL])
        frames.append(combined)

    if not frames:
        raise EngineError("prepare_inference_panel produced 0 rows across all series")
    out = pd.concat(frames, ignore_index=True)
    out[ts_id_col] = out[ts_id_col].astype(str)
    for col in out.columns:
        if col not in (ts_id_col, date_col, _SPLIT_COL) and pd.api.types.is_numeric_dtype(df[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    return out


def resolve_prior_tuning_artifact_uri(
    prior_run_id: str,
    model_type: str,
    *,
    settings: Settings,
    bq_client: Any = None,
) -> str | None:
    """Look up a previously saved ``stage_1_tuning_result_artifact_uri`` in BigQuery by ``run_id``.

    Checks ``forecast_metadata`` (``model_artifact`` and
    ``best_params.stage_1_tuning_result_artifact_uri``) and ``run_jobs.job_telemetry`` so users can
    warm-start a new Tabular Workflow run simply by setting
    ``"reuse_tuning_from_run_id": "<prior_run_id>"`` in ``model_params``.
    """
    from google.cloud import bigquery

    client = bq_client or bigquery_client(settings.project_id)
    meta_table = settings.registry_table_ref("forecast_metadata")
    sql = (
        f"SELECT model_artifact, TO_JSON_STRING(best_params) AS best_params_json "
        f"FROM `{meta_table}` "
        f"WHERE run_id = @run_id AND model_type = @model_type "
        f"LIMIT 1"
    )
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("run_id", "STRING", prior_run_id),
            bigquery.ScalarQueryParameter("model_type", "STRING", model_type),
        ]
    )
    try:
        rows = list(client.query(sql, job_config=job_config).result())
    except Exception as exc:  # noqa: BLE001
        _log.warning(
            "Could not query forecast_metadata for reuse_tuning_from_run_id=%r (%s)",
            prior_run_id,
            exc,
        )
        return None

    for row in rows:
        if row.get("best_params_json"):
            try:
                bp = json.loads(row["best_params_json"])
                uri = bp.get("stage_1_tuning_result_artifact_uri")
                if isinstance(uri, str) and uri.startswith("gs://"):
                    return uri
            except (ValueError, TypeError) as exc:
                _log.debug("Failed to parse best_params_json for prior tuning URI: %s", exc)
        art = row.get("model_artifact")
        if isinstance(art, str) and art.startswith("gs://") and "tuning" in art:
            return art
    return None


def _as_int(value: object, *, what: str) -> int:
    """``value`` as an ``int`` — the ``model_params`` scalars are typed as a union that admits lists
    (models take grids), so a list or null where a count belongs is named rather than left to
    ``int()``'s own message."""
    if isinstance(value, (int, float, str)):
        return int(value)
    raise EngineError(f"model_params.{what} must be a number, got {type(value).__name__}")


def plan_automl_model(
    cfg: RunConfig,
    model_type: str,
    panel_df: pd.DataFrame,
    *,
    run_id: str,
    horizon: int | None = None,
    artifact_root: str = "gs://scale-forecasting-artifacts",
    service_account: str | None = None,
    subnetwork_uri: str | None = None,
    prior_tuning_uri: str | None = None,
    root_subdir: str | None = None,
) -> AutoMLModelPlan:
    """Resolve the complete execution plan for one ``automl`` model (pure)."""
    fc = cfg.resolve_family_compute("automl")
    automl_mode = fc.automl_mode or cfg.compute.automl_mode
    authored = dict(cfg.model_params.get(model_type, {}))
    eff_horizon = int(horizon or cfg.data.horizon)

    default_ctx = max(eff_horizon, min(eff_horizon * 2, 60))
    context_window = _as_int(authored.get("context_window", default_ctx), what="context_window")
    budget = _as_int(
        authored.get("train_budget_milli_node_hours", 1000), what="train_budget_milli_node_hours"
    )
    objective = str(authored.get("optimization_objective", "minimize-rmse"))
    quantiles = resolve_quantiles([0.8, 0.95], authored.get("quantiles"))
    enable_explainability = bool(
        authored.get("enable_explainability", authored.get("generate_explanation", True))
    )
    max_num_trials = _as_int(authored.get("max_num_trials", 15), what="max_num_trials")

    tuning_uri = (
        str(authored["stage_1_tuning_result_artifact_uri"])
        if authored.get("stage_1_tuning_result_artifact_uri")
        else prior_tuning_uri
    )
    reuse_run_id = (
        str(authored["reuse_tuning_from_run_id"])
        if authored.get("reuse_tuning_from_run_id")
        else None
    )

    unit, count = map_freq_to_granularity(cfg.data.freq)
    if "data_granularity_unit" in authored:
        unit = str(authored["data_granularity_unit"])
    if "data_granularity_count" in authored:
        count = _as_int(authored["data_granularity_count"], what="data_granularity_count")

    # Right-size Dataflow evaluation and BatchPrediction replica bounds so small/medium panels do
    # not default to 22-25 workers and never violate starting <= max.
    max_df_workers = _as_int(
        authored.get("evaluation_dataflow_max_num_workers")
        or authored.get("dataflow_max_num_workers")
        or fc.max_workers
        or fc.workers
        or 2,
        what="evaluation_dataflow_max_num_workers",
    )
    start_df_workers = min(
        _as_int(
            authored.get("evaluation_dataflow_starting_num_workers") or fc.min_workers or 1,
            what="evaluation_dataflow_starting_num_workers",
        ),
        max_df_workers,
    )
    df_machine = str(
        authored.get("evaluation_dataflow_machine_type")
        or authored.get("dataflow_machine_type")
        or "n1-standard-4"
    )

    max_bp_replicas = _as_int(
        authored.get("evaluation_batch_predict_max_replica_count")
        or fc.max_workers
        or fc.workers
        or 2,
        what="evaluation_batch_predict_max_replica_count",
    )
    start_bp_replicas = min(
        _as_int(
            authored.get("evaluation_batch_predict_starting_replica_count") or fc.min_workers or 1,
            what="evaluation_batch_predict_starting_replica_count",
        ),
        max_bp_replicas,
    )
    bp_machine = str(authored.get("evaluation_batch_predict_machine_type", "n1-highmem-8"))

    # Worker pool overrides for Stage 1 Tuner and Stage 2 Trainer when hardware=="gpu" or explicit
    # machine_type is configured.
    tuner_override: list[dict[str, Any]] | None = None
    trainer_override: list[dict[str, Any]] | None = None
    if (
        fc.hardware == "gpu"
        or fc.machine_type is not None
        or "trainer_machine_type" in authored
        or "trainer_replica_count" in authored
    ):
        mt = str(authored.get("trainer_machine_type") or fc.machine_type or "n1-standard-8")
        # Vertex AutoML Stage 1/2 custom training containers support n1-* / g2-* / a2-* shapes; map
        # n2-standard-* to n1-standard-* when overriding Tabular Workflow worker pools.
        if mt.startswith("n2-standard-"):
            mt = mt.replace("n2-standard-", "n1-standard-", 1)
        machine_spec: dict[str, Any] = {"machine_type": mt}
        if fc.hardware == "gpu" and fc.gpu_type:
            machine_spec["accelerator_type"] = _VERTEX_ACCELERATOR_MAP.get(
                fc.gpu_type, "NVIDIA_TESLA_T4"
            )
            machine_spec["accelerator_count"] = max(1, fc.accelerator_count)
        replicas = max(
            1,
            _as_int(
                authored.get("trainer_replica_count") or fc.workers or 1,
                what="trainer_replica_count",
            ),
        )
        pool_spec = [{"machine_spec": machine_spec, "replica_count": replicas}]
        tuner_override = pool_spec
        trainer_override = pool_spec

    eff_cfg = effective_config_for_model(cfg, get_model(model_type), model_type)
    (
        col_specs,
        attr_cols,
        avail_cols,
        unavail_cols,
    ) = build_automl_column_specs(eff_cfg, panel_df)

    extra: dict[str, Any] = {}
    for k in (
        "holiday_regions",
        "hierarchy_group_columns",
        "hierarchy_group_total_weight",
        "hierarchy_temporal_total_weight",
        "hierarchy_group_temporal_total_weight",
        "window_stride_length",
        "window_max_count",
        "additional_experiments",
        "run_evaluation",
        "enable_probabilistic_inference",
        "max_parallel_trial_count",
        "stage_1_num_parallel_trials",
        "stage_2_num_parallel_trials",
        "num_selected_trials",
        "dataflow_disk_size_gb",
    ):
        if k in authored:
            extra[k] = authored[k]

    df_subnetwork = authored.get("dataflow_subnetwork") or subnetwork_uri
    if df_subnetwork:
        extra["dataflow_subnetwork"] = str(df_subnetwork)
        extra["dataflow_use_public_ips"] = bool(authored.get("dataflow_use_public_ips", False))
    elif "dataflow_use_public_ips" in authored:
        extra["dataflow_use_public_ips"] = bool(authored["dataflow_use_public_ips"])

    resolved_sa = (
        str(authored.get("trainer_service_account") or authored.get("dataflow_service_account"))
        if (authored.get("trainer_service_account") or authored.get("dataflow_service_account"))
        else service_account
    )

    clean_root = artifact_root.rstrip("/")
    safe_model = model_type.replace("@", "__")
    base_root_dir = f"{clean_root}/{run_id}/tabular_workflow/{safe_model}"
    sub = root_subdir.strip("/") if root_subdir else ""
    root_dir = f"{base_root_dir}/{sub}" if sub else base_root_dir

    return AutoMLModelPlan(
        model_type=model_type,
        automl_mode=automl_mode,
        root_dir=root_dir,
        context_window=context_window,
        horizon=eff_horizon,
        data_granularity_unit=unit,
        data_granularity_count=count,
        optimization_objective=objective,
        train_budget_milli_node_hours=budget,
        quantiles=quantiles,
        enable_explainability=enable_explainability,
        stage_1_tuning_result_artifact_uri=tuning_uri,
        reuse_tuning_from_run_id=reuse_run_id,
        max_num_trials=max_num_trials,
        trainer_service_account=resolved_sa,
        evaluation_dataflow_machine_type=df_machine,
        evaluation_dataflow_starting_num_workers=start_df_workers,
        evaluation_dataflow_max_num_workers=max_df_workers,
        evaluation_batch_predict_machine_type=bp_machine,
        evaluation_batch_predict_starting_replica_count=start_bp_replicas,
        evaluation_batch_predict_max_replica_count=max_bp_replicas,
        stage_1_tuner_worker_pool_specs_override=tuner_override,
        stage_2_trainer_worker_pool_specs_override=trainer_override,
        column_specs=col_specs,
        time_series_attribute_columns=attr_cols,
        available_at_forecast_columns=avail_cols,
        unavailable_at_forecast_columns=unavail_cols,
        extra_params=extra,
    )


SPLIT_COL = _SPLIT_COL
future_dates = _future_dates
GRANULARITY_MAP = _GRANULARITY_MAP
VERTEX_ACCELERATOR_MAP = _VERTEX_ACCELERATOR_MAP
as_int = _as_int
