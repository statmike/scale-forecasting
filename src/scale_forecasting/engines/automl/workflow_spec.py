"""Tabular Workflow KFP pipeline spec compilation, training job specs, and batch prediction "
"parsing."""

from __future__ import annotations

import contextlib
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ...errors import EngineError
from ...models import base_model_name
from ...models.base_model import PREDICTION_COLUMNS

if TYPE_CHECKING:
    from ...config import RunConfig
from collections.abc import Mapping
from types import MappingProxyType

from .planner import (
    SPLIT_COL as _SPLIT_COL,
)
from .planner import (
    AutoMLModelPlan,
)


def compile_tabular_workflow_spec(
    plan: AutoMLModelPlan,
    *,
    project_id: str,
    region: str,
    train_bq_uri: str,
    ts_id_col: str,
    date_col: str,
    target_col: str,
    output_dir: str | Path,
) -> tuple[str, dict[str, Any]]:
    """Compile the GCPC Tabular Workflow for Forecasting YAML and parameter dict.

    Uses ``google_cloud_pipeline_components.preview.automl.forecasting`` pipeline builders:
    - ``vertex_l2l``: ``get_learn_to_learn_forecasting_pipeline_and_parameters``
    - ``vertex_tide``: ``get_time_series_dense_encoder_forecasting_pipeline_and_parameters``
    - ``vertex_tft``: ``get_temporal_fusion_transformer_forecasting_pipeline_and_parameters``
    - ``vertex_seq2seq``: ``get_sequence_to_sequence_forecasting_pipeline_and_parameters``
    """
    import shutil

    from google_cloud_pipeline_components.preview.automl import forecasting as gcpc_fc

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model = base_model_name(plan.model_type)

    # Pass {"auto": [...]} so Vertex AI Feature Transform Engine resolves BigQuery native column
    # types (TIMESTAMP, DATETIME, DATE, FLOAT64, STRING) directly from BigQuery table stats.
    transformations: dict[str, list[str]] = {
        "auto": [spec["column_name"] for spec in plan.column_specs]
    }
    run_eval = bool(plan.extra_params.get("run_evaluation", False))

    common_kwargs: dict[str, Any] = {
        "project": project_id,
        "location": region,
        "root_dir": plan.root_dir,
        "time_column": date_col,
        "time_series_identifier_columns": [ts_id_col],
        "target_column": target_col,
        "forecast_horizon": plan.horizon,
        "context_window": plan.context_window,
        "optimization_objective": plan.optimization_objective,
        "transformations": transformations,
        "train_budget_milli_node_hours": float(plan.train_budget_milli_node_hours),
        "time_series_attribute_columns": plan.time_series_attribute_columns,
        "available_at_forecast_columns": plan.available_at_forecast_columns,
        "unavailable_at_forecast_columns": plan.unavailable_at_forecast_columns,
        "data_source_bigquery_table_path": train_bq_uri,
        "predefined_split_key": _SPLIT_COL,
        "feature_transform_engine_dataflow_machine_type": plan.evaluation_dataflow_machine_type,
        "feature_transform_engine_dataflow_max_num_workers": (
            plan.evaluation_dataflow_max_num_workers
        ),
        "evaluation_dataflow_machine_type": plan.evaluation_dataflow_machine_type,
        "evaluation_dataflow_starting_num_workers": plan.evaluation_dataflow_starting_num_workers,
        "evaluation_dataflow_max_num_workers": plan.evaluation_dataflow_max_num_workers,
        "evaluation_batch_predict_machine_type": plan.evaluation_batch_predict_machine_type,
        "evaluation_batch_predict_starting_replica_count": (
            plan.evaluation_batch_predict_starting_replica_count
        ),
        "evaluation_batch_predict_max_replica_count": (
            plan.evaluation_batch_predict_max_replica_count
        ),
        "run_evaluation": run_eval,
    }
    if run_eval:
        bq_parts = train_bq_uri.removeprefix("bq://").split(".")
        if len(bq_parts) >= 2:
            common_kwargs["evaluated_examples_bigquery_path"] = f"bq://{bq_parts[0]}.{bq_parts[1]}"

    if plan.stage_1_tuning_result_artifact_uri:
        common_kwargs["stage_1_tuning_result_artifact_uri"] = (
            plan.stage_1_tuning_result_artifact_uri
        )
    if plan.stage_1_tuner_worker_pool_specs_override:
        common_kwargs["stage_1_tuner_worker_pool_specs_override"] = (
            plan.stage_1_tuner_worker_pool_specs_override
        )
    if plan.stage_2_trainer_worker_pool_specs_override:
        common_kwargs["stage_2_trainer_worker_pool_specs_override"] = (
            plan.stage_2_trainer_worker_pool_specs_override
        )
    if plan.trainer_service_account:
        common_kwargs["dataflow_service_account"] = plan.trainer_service_account
    if "dataflow_subnetwork" in plan.extra_params:
        common_kwargs["dataflow_subnetwork"] = str(plan.extra_params["dataflow_subnetwork"])
    if "dataflow_use_public_ips" in plan.extra_params:
        common_kwargs["dataflow_use_public_ips"] = bool(
            plan.extra_params["dataflow_use_public_ips"]
        )

    if "holiday_regions" in plan.extra_params:
        common_kwargs["holiday_regions"] = plan.extra_params["holiday_regions"]
    if "window_stride_length" in plan.extra_params:
        common_kwargs["window_stride_length"] = plan.extra_params["window_stride_length"]
    if "window_max_count" in plan.extra_params:
        common_kwargs["window_max_count"] = plan.extra_params["window_max_count"]
    if "stage_1_num_parallel_trials" in plan.extra_params:
        common_kwargs["stage_1_num_parallel_trials"] = int(
            plan.extra_params["stage_1_num_parallel_trials"]
        )
    elif "max_parallel_trial_count" in plan.extra_params:
        common_kwargs["stage_1_num_parallel_trials"] = int(
            plan.extra_params["max_parallel_trial_count"]
        )
    if "stage_2_num_parallel_trials" in plan.extra_params:
        common_kwargs["stage_2_num_parallel_trials"] = int(
            plan.extra_params["stage_2_num_parallel_trials"]
        )
    elif "stage_1_num_parallel_trials" in common_kwargs:
        common_kwargs["stage_2_num_parallel_trials"] = common_kwargs["stage_1_num_parallel_trials"]

    if base_model != "vertex_tft":
        if "num_selected_trials" in plan.extra_params:
            common_kwargs["num_selected_trials"] = int(plan.extra_params["num_selected_trials"])
        elif plan.max_num_trials < 10:
            common_kwargs["num_selected_trials"] = max(1, int(plan.max_num_trials))

    if base_model in ("vertex_l2l", "vertex_tide"):
        # Per Vertex AI Forecasting docs, enable_probabilistic_inference is incompatible with
        # minimize-quantile-loss; pass quantiles directly when using minimize-quantile-loss.
        if plan.optimization_objective == "minimize-quantile-loss":
            common_kwargs["enable_probabilistic_inference"] = False
            common_kwargs["quantiles"] = plan.quantiles
        elif plan.extra_params.get("enable_probabilistic_inference"):
            common_kwargs["enable_probabilistic_inference"] = True
        if "hierarchy_group_columns" in plan.extra_params:
            common_kwargs["group_columns"] = plan.extra_params["hierarchy_group_columns"]
        if "hierarchy_group_total_weight" in plan.extra_params:
            common_kwargs["group_total_weight"] = float(
                plan.extra_params["hierarchy_group_total_weight"]
            )
        if "hierarchy_temporal_total_weight" in plan.extra_params:
            common_kwargs["temporal_total_weight"] = float(
                plan.extra_params["hierarchy_temporal_total_weight"]
            )
        if "hierarchy_group_temporal_total_weight" in plan.extra_params:
            common_kwargs["group_temporal_total_weight"] = float(
                plan.extra_params["hierarchy_group_temporal_total_weight"]
            )

    if base_model == "vertex_tide":
        src_path, params = (
            gcpc_fc.get_time_series_dense_encoder_forecasting_pipeline_and_parameters(
                **common_kwargs
            )
        )
    elif base_model == "vertex_seq2seq":
        src_path, params = gcpc_fc.get_sequence_to_sequence_forecasting_pipeline_and_parameters(
            **common_kwargs
        )
    elif base_model == "vertex_tft":
        src_path, params = (
            gcpc_fc.get_temporal_fusion_transformer_forecasting_pipeline_and_parameters(
                **common_kwargs
            )
        )
    else:
        src_path, params = gcpc_fc.get_learn_to_learn_forecasting_pipeline_and_parameters(
            **common_kwargs
        )

    safe_model = plan.model_type.replace("@", "__")
    dest_path = out_dir / f"{safe_model}_pipeline.yaml"
    if Path(src_path).is_file() and Path(src_path).resolve() != dest_path.resolve():
        shutil.copyfile(src_path, dest_path)
        return str(dest_path), params
    return str(src_path), params


# The ``aiplatform`` trainer class for each AutoML model in ``training_job`` mode. All four share
# one constructor and one ``run()`` signature (they subclass the SDK's ``_ForecastingTrainingJob``),
# so `training_job_kwargs` / `training_run_kwargs` serve every entry. Names are the SDK's own and
# a unit test resolves each against the installed SDK — a map that quietly fell back to the L2L
# trainer when a name was misspelled trained the wrong architecture without a word.
TRAINING_JOB_CLASSES: Mapping[str, str] = MappingProxyType(
    {
        "vertex_l2l": "AutoMLForecastingTrainingJob",
        "vertex_tide": "TimeSeriesDenseEncoderForecastingTrainingJob",
        "vertex_tft": "TemporalFusionTransformerForecastingTrainingJob",
        "vertex_seq2seq": "SequenceToSequencePlusForecastingTrainingJob",
    }
)


def training_job_class(aiplatform_module: Any, model_type: str) -> Any:
    """The trainer class `TRAINING_JOB_CLASSES` names for ``model_type``, from the given SDK module.

    Raises `EngineError` — never substitutes — when the SDK lacks the class: a user who asked for
    ``vertex_seq2seq`` must get seq2seq or an error, not L2L under a seq2seq label.
    """
    base_model = base_model_name(model_type)
    try:
        class_name = TRAINING_JOB_CLASSES[base_model]
    except KeyError:
        raise EngineError(
            f"'{model_type}' has no training_job trainer; choose one of "
            f"{sorted(TRAINING_JOB_CLASSES)} or use automl_mode='tabular_workflow'."
        ) from None
    trainer = getattr(aiplatform_module, class_name, None)
    if trainer is None:
        raise EngineError(
            f"The installed google-cloud-aiplatform has no '{class_name}' (needed for "
            f"'{model_type}' in automl_mode='training_job'). Upgrade the SDK or use "
            "automl_mode='tabular_workflow'."
        )
    return trainer


def training_job_kwargs(plan: AutoMLModelPlan, job_prefix: str) -> dict[str, Any]:
    """Constructor kwargs for the ``aiplatform.*ForecastingTrainingJob`` of ``training_job`` mode.

    Pure, and named once so a test can bind them against the installed SDK's signature. The
    keyword vocabulary here is the SDK's, not ours — ``column_specs`` maps each column to one of
    ``AutoMLTabularTrainingJob.column_data_types`` — and a mocked trainer accepts a misspelling the
    real class rejects at the first live run.
    """
    return {
        "display_name": f"sf-train-{job_prefix}",
        "optimization_objective": plan.optimization_objective,
        "column_specs": {spec["column_name"]: spec["data_type"] for spec in plan.column_specs},
    }


def training_run_kwargs(plan: AutoMLModelPlan, cfg: RunConfig, dataset: Any) -> dict[str, Any]:
    """``run()`` kwargs for the training job `training_job_kwargs` constructs (pure).

    Quantiles are only meaningful to the quantile-loss objective; the SDK rejects them otherwise,
    so they are passed as ``None`` for every other objective.
    """
    return {
        "dataset": dataset,
        "target_column": cfg.data.target_col,
        "time_column": cfg.data.date_col,
        "time_series_identifier_column": cfg.data.ts_id_col,
        "unavailable_at_forecast_columns": plan.unavailable_at_forecast_columns,
        "available_at_forecast_columns": plan.available_at_forecast_columns,
        "time_series_attribute_columns": plan.time_series_attribute_columns,
        "forecast_horizon": plan.horizon,
        "context_window": plan.context_window,
        "data_granularity_unit": plan.data_granularity_unit,
        "data_granularity_count": plan.data_granularity_count,
        "predefined_split_column_name": _SPLIT_COL,
        "budget_milli_node_hours": plan.train_budget_milli_node_hours,
        "quantiles": (
            plan.quantiles if plan.optimization_objective == "minimize-quantile-loss" else None
        ),
        "sync": True,
    }


def extract_pipeline_artifacts(pipeline_job: Any) -> dict[str, Any]:
    """Extract tuning result GCS URI, uploaded Model resource name, and task telemetry (pure).

    Inspects ``pipeline_job.gca_resource.job_detail.task_details`` from a completed Vertex AI
    Tabular Workflow ``PipelineJob`` to capture:
    - ``stage_1_tuning_result_artifact_uri`` (for warm-starting future runs)
    - ``vertex_model_resource_name`` (or ``unmanaged_container_model_uri`` for BatchPrediction)
    - ``evaluation_metrics_uri``
    """
    info: dict[str, Any] = {
        "pipeline_job_resource_name": getattr(pipeline_job, "resource_name", None),
        "stage_1_tuning_result_artifact_uri": None,
        "vertex_model_resource_name": None,
        "unmanaged_container_model_uri": None,
        "evaluation_metrics_uri": None,
    }
    gca = getattr(pipeline_job, "gca_resource", None)
    job_detail = getattr(gca, "job_detail", None)
    task_details = getattr(job_detail, "task_details", None) or []

    for task in task_details:
        outputs = getattr(task, "outputs", None) or {}
        for out_key, out_val in outputs.items():
            artifacts = getattr(out_val, "artifacts", None) or []
            for art in artifacts:
                uri = getattr(art, "uri", "") or ""
                metadata = dict(getattr(art, "metadata", None) or {})
                if out_key == "tuning_result_output" and uri:
                    info["stage_1_tuning_result_artifact_uri"] = uri
                elif out_key == "model" and (uri or metadata.get("resourceName")):
                    info["vertex_model_resource_name"] = metadata.get("resourceName") or uri
                elif out_key == "unmanaged_container_model" and uri:
                    info["unmanaged_container_model_uri"] = uri
                elif out_key == "evaluation_metrics" and uri:
                    info["evaluation_metrics_uri"] = uri

    return info


def _to_seq(val: Any) -> list[Any] | None:
    if isinstance(val, list):
        return val
    if isinstance(val, tuple):
        return list(val)
    if isinstance(val, np.ndarray):
        return val.tolist()
    return None


def _parse_json_or_dict(val: Any) -> dict[str, Any] | list[Any] | None:
    if val is None:
        return None
    if isinstance(val, dict):
        return val
    seq = _to_seq(val)
    if seq is not None:
        return seq
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            parsed = json.loads(s)
            if isinstance(parsed, (dict, list)):
                return parsed
        except (ValueError, TypeError):
            return None
    return None


def _extract_prediction_value_and_bounds(
    pred_obj: Any,
    *,
    quantiles: list[float],
    intervals: list[float],
) -> tuple[float, float, float, float, float]:
    """Extract `(yhat, lower_80, upper_80, lower_95, upper_95)` from a Vertex prediction cell."""
    yhat = float("nan")
    q_map: dict[float, float] = {}

    if isinstance(pred_obj, (int, float, np.number)) and not isinstance(pred_obj, bool):
        yhat = float(pred_obj)
    else:
        parsed = _parse_json_or_dict(pred_obj)
        if isinstance(parsed, dict):
            raw_val = parsed.get("value")
            if raw_val is not None:
                with contextlib.suppress(ValueError, TypeError):
                    yhat = float(raw_val)
            # In Vertex AI Forecasting BigQuery BatchPrediction output:
            # - `quantile_values` is ARRAY<FLOAT64> of quantile probabilities ([0.1, 0.5, 0.9])
            # - `quantile_predictions` is ARRAY<FLOAT64> of predicted values ([95.0, 105.5, 116.0])
            # In JSONL/test dicts, `quantiles` holds probabilities and `quantile_values` holds
            # predicted values. Support both schemas and numpy array materializations.
            raw_q_preds = parsed.get("quantile_predictions")
            q_preds_seq = _to_seq(raw_q_preds)
            if q_preds_seq is None and isinstance(raw_q_preds, dict):
                q_preds_seq = _to_seq(raw_q_preds.get("values"))
            raw_q_values = _to_seq(parsed.get("quantile_values"))
            raw_quantiles = _to_seq(parsed.get("quantiles"))

            q_keys: list[Any] | None
            q_vals: list[Any] | None
            if q_preds_seq is not None and raw_q_values is not None:
                q_keys = raw_q_values
                q_vals = q_preds_seq
            else:
                q_keys = raw_quantiles or quantiles
                q_vals = raw_q_values or _to_seq(parsed.get("values")) or q_preds_seq

            if isinstance(q_keys, list) and isinstance(q_vals, list) and len(q_keys) == len(q_vals):
                for qk, qv in zip(q_keys, q_vals, strict=False):
                    with contextlib.suppress(ValueError, TypeError):
                        q_map[round(float(qk), 4)] = float(qv)
            if math.isnan(yhat) and 0.5 in q_map:
                yhat = q_map[0.5]

    def _bound(level: float, is_upper: bool) -> float:
        if level not in intervals or not q_map:
            return float("nan")
        target_q = round(
            (1.0 + level) / 2.0 if is_upper else (1.0 - level) / 2.0,
            4,
        )
        if target_q in q_map:
            return q_map[target_q]
        # Nearest available quantile on the requested side of 0.5.
        candidates = [
            (abs(q - target_q), v) for q, v in q_map.items() if (q > 0.5 if is_upper else q < 0.5)
        ]
        if candidates:
            candidates.sort(key=lambda item: item[0])
            return candidates[0][1]
        return float("nan")

    return (
        yhat,
        _bound(0.8, False),
        _bound(0.8, True),
        _bound(0.95, False),
        _bound(0.95, True),
    )


def _extract_step_explanation(exp_obj: Any) -> dict[str, Any] | None:
    """Extract normalized `{"baseline_score": float, "attributions": {feature: float}}` (pure)."""
    parsed = _parse_json_or_dict(exp_obj)
    if not isinstance(parsed, dict):
        return None

    # Already normalized format
    if "attributions" in parsed and isinstance(parsed["attributions"], dict):
        attrs: dict[str, float] = {}
        for k, v in parsed["attributions"].items():
            if isinstance(v, (int, float, np.number)) and math.isfinite(float(v)):
                attrs[str(k)] = round(float(v), 6)
        base = parsed.get("baseline_score", 0.0)
        return {
            "baseline_score": round(float(base), 6)
            if isinstance(base, (int, float, np.number))
            else 0.0,
            "attributions": attrs,
        }

    # Vertex AI BatchPrediction explanation format:
    # {"attributions": [{"baseline_score": ..., "feature_attributions": {"col": val_or_list}}]}
    attributions_list = _to_seq(parsed.get("attributions"))
    if attributions_list:
        first = attributions_list[0]
        if isinstance(first, dict):
            baseline = first.get("baseline_score")
            if baseline is None:
                baseline = first.get("baselineScore")
            if baseline is None:
                baseline = first.get("baselineOutputValue", 0.0)
            feat_attrs = (
                first.get("feature_attributions")
                or first.get("featureAttributions")
                or _parse_json_or_dict(first.get("feature_attributions"))
                or {}
            )
            flat_attrs: dict[str, float] = {}
            if isinstance(feat_attrs, dict):
                for feat, raw in feat_attrs.items():
                    if isinstance(raw, (int, float, np.number)) and math.isfinite(float(raw)):
                        flat_attrs[str(feat)] = round(float(raw), 6)
                    else:
                        seq_raw = _to_seq(raw)
                        if seq_raw is not None:
                            numeric_vals = [
                                float(x)
                                for x in seq_raw
                                if isinstance(x, (int, float, np.number))
                                and math.isfinite(float(x))
                            ]
                            if numeric_vals:
                                # Sum attribution across temporal context lags for this feature.
                                flat_attrs[str(feat)] = round(float(sum(numeric_vals)), 6)
            if flat_attrs:
                return {
                    "baseline_score": round(float(baseline), 6)
                    if isinstance(baseline, (int, float, np.number))
                    and math.isfinite(float(baseline))
                    else 0.0,
                    "attributions": flat_attrs,
                }

    # Fallback: TFT native feature importance (`tft_feature_importance`)
    tft_imp = parsed.get("tft_feature_importance")
    if isinstance(tft_imp, dict):
        cols = _to_seq(tft_imp.get("attribute_columns")) or []
        weights = _to_seq(tft_imp.get("attribute_weights")) or []
        ctx_cols = _to_seq(tft_imp.get("context_columns")) or []
        ctx_weights = _to_seq(tft_imp.get("context_weights")) or []
        horizon_cols = _to_seq(tft_imp.get("horizon_columns")) or []
        horizon_weights = _to_seq(tft_imp.get("horizon_weights")) or []
        tft_attrs: dict[str, float] = {}
        for c_list, w_list in (
            (cols, weights),
            (ctx_cols, ctx_weights),
            (horizon_cols, horizon_weights),
        ):
            for c, w in zip(c_list, w_list, strict=False):
                if isinstance(w, (int, float, np.number)) and math.isfinite(float(w)):
                    tft_attrs[str(c)] = round(tft_attrs.get(str(c), 0.0) + float(w), 6)
        if tft_attrs:
            return {"baseline_score": 0.0, "attributions": tft_attrs}

    return None


def parse_batch_predictions_and_explanations(
    bq_pred_df: pd.DataFrame,
    *,
    ts_id_col: str,
    date_col: str,
    target_col: str,
    quantiles: list[float] | None = None,
    intervals: list[float] | None = None,
    expected_dates_by_series: dict[str, pd.DatetimeIndex] | None = None,
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, list[dict[str, Any] | None]],
    dict[str, dict[str, float]],
]:
    """Parse Vertex AI ``BatchPredictionJob`` output table into predictions and explanations.

    Returns:
    1. ``predictions_by_series[ts_id]``: DataFrame with canonical ``PREDICTION_COLUMNS``
       (``ds``, ``yhat``, ``yhat_raw``, ``yhat_lower``, ``yhat_upper``, ``quantiles``).
    2. ``explanations_by_series[ts_id]``: Tier 2 per-horizon-step local explanation dicts.
    3. ``global_attributions_by_series[ts_id]``: Tier 1 series-level mean ``|attribution|`` per
       feature across the forecast horizon.
    """
    eff_quantiles = quantiles or [0.1, 0.5, 0.9]
    eff_intervals = intervals or [0.8, 0.95]

    pred_col_candidates = [
        f"predicted_{target_col}",
        "predicted_on_target",
        "prediction",
        "yhat",
    ]
    pred_col = next((c for c in pred_col_candidates if c in bq_pred_df.columns), None)
    if pred_col is None:
        pred_col = next(
            (c for c in bq_pred_df.columns if c.startswith("predicted_")),
            target_col if target_col in bq_pred_df.columns else None,
        )
    if pred_col is None:
        raise EngineError(
            f"Vertex BatchPrediction output is missing a prediction column "
            f"(columns: {list(bq_pred_df.columns)})"
        )

    exp_col = next(
        (c for c in ("explanation", "explanations") if c in bq_pred_df.columns),
        None,
    )

    df = bq_pred_df.copy()
    df[ts_id_col] = df[ts_id_col].astype(str)
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    if target_col in df.columns and target_col != pred_col:
        null_mask = df[target_col].isna()
        if null_mask.any():
            df = df[null_mask].copy()

    df = df.sort_values([ts_id_col, date_col], kind="mergesort").reset_index(drop=True)

    predictions_by_series: dict[str, pd.DataFrame] = {}
    explanations_by_series: dict[str, list[dict[str, Any] | None]] = {}
    global_attributions_by_series: dict[str, dict[str, float]] = {}

    for ts_id, grp in df.groupby(ts_id_col, sort=False):
        tid = str(ts_id)
        sub = grp
        if expected_dates_by_series is not None and tid in expected_dates_by_series:
            exp_dates = pd.to_datetime(expected_dates_by_series[tid]).tz_localize(None)
            sub = sub[sub[date_col].isin(exp_dates)]
        if sub.empty:
            continue

        ds_list: list[pd.Timestamp] = []
        yhat_list: list[float] = []
        lower_list: list[float] = []
        upper_list: list[float] = []
        quantiles_json_list: list[str] = []
        step_exps: list[dict[str, Any] | None] = []
        attr_accum: dict[str, list[float]] = {}

        for _, row in sub.iterrows():
            yhat, l80, u80, l95, u95 = _extract_prediction_value_and_bounds(
                row[pred_col], quantiles=eff_quantiles, intervals=eff_intervals
            )
            ds_list.append(pd.Timestamp(row[date_col]))
            yhat_list.append(yhat)
            lower_list.append(l80)
            upper_list.append(u80)
            q_dict = {
                k: v
                for k, v in (
                    ("0.025", l95),
                    ("0.1", l80),
                    ("0.5", yhat),
                    ("0.9", u80),
                    ("0.975", u95),
                )
                if math.isfinite(v)
            }
            quantiles_json_list.append(json.dumps(q_dict))

            step_exp = _extract_step_explanation(row[exp_col]) if exp_col else None
            step_exps.append(step_exp)
            if step_exp and isinstance(step_exp.get("attributions"), dict):
                for feat, val in step_exp["attributions"].items():
                    attr_accum.setdefault(feat, []).append(abs(float(val)))

        ds_ns = pd.DatetimeIndex(ds_list).as_unit("ns")
        pred_df = pd.DataFrame(
            {
                "ds": ds_ns,
                "yhat": np.asarray(yhat_list, dtype=float),
                "yhat_raw": np.asarray(yhat_list, dtype=float),
                "yhat_lower": np.asarray(lower_list, dtype=float),
                "yhat_upper": np.asarray(upper_list, dtype=float),
                "quantiles": pd.array(quantiles_json_list, dtype="string"),
            },
            columns=list(PREDICTION_COLUMNS),
        )
        predictions_by_series[tid] = pred_df
        if any(e is not None for e in step_exps):
            explanations_by_series[tid] = step_exps
        if attr_accum:
            global_attributions_by_series[tid] = {
                feat: round(float(np.mean(vals)), 6) for feat, vals in attr_accum.items()
            }

    return predictions_by_series, explanations_by_series, global_attributions_by_series


to_seq = _to_seq
parse_json_or_dict = _parse_json_or_dict
extract_prediction_value_and_bounds = _extract_prediction_value_and_bounds
extract_step_explanation = _extract_step_explanation
