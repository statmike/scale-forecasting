"""Vertex AI AutoML / Tabular Workflows forecasting engine — thin facade."""

from __future__ import annotations

from .automl.executor import BATCH_PREDICT_FALLBACK_SHAPES as _BATCH_PREDICT_FALLBACK_SHAPES
from .automl.executor import batch_predict_with_fallback as _batch_predict_with_fallback
from .automl.executor import drop_bq_tables as _drop_bq_tables
from .automl.executor import execute_automl_fit_and_predict as _execute_automl_fit_and_predict
from .automl.executor import find_reusable_pipeline_artifacts as _find_reusable_pipeline_artifacts
from .automl.executor import is_batch_predict_stockout as _is_batch_predict_stockout
from .automl.executor import stage_dataframe_to_bq as _stage_dataframe_to_bq
from .automl.executor import start_stage1_trial_cap_watcher as _start_stage1_trial_cap_watcher
from .automl.planner import GRANULARITY_MAP as _GRANULARITY_MAP
from .automl.planner import SPLIT_COL as _SPLIT_COL
from .automl.planner import VERTEX_ACCELERATOR_MAP as _VERTEX_ACCELERATOR_MAP
from .automl.planner import (
    AutoMLModelPlan,
    build_automl_column_specs,
    map_freq_to_granularity,
    plan_automl_model,
    prepare_inference_panel,
    prepare_training_panel,
    resolve_prior_tuning_artifact_uri,
    resolve_quantiles,
)
from .automl.planner import as_int as _as_int
from .automl.planner import future_dates as _future_dates
from .automl.runner import execute_automl_model_cells, run
from .automl.workflow_spec import (
    TRAINING_JOB_CLASSES,
    compile_tabular_workflow_spec,
    extract_pipeline_artifacts,
    parse_batch_predictions_and_explanations,
    training_job_class,
    training_job_kwargs,
    training_run_kwargs,
)
from .automl.workflow_spec import (
    extract_prediction_value_and_bounds as _extract_prediction_value_and_bounds,
)
from .automl.workflow_spec import extract_step_explanation as _extract_step_explanation
from .automl.workflow_spec import parse_json_or_dict as _parse_json_or_dict
from .automl.workflow_spec import to_seq as _to_seq

__all__ = [
    "TRAINING_JOB_CLASSES",
    "_BATCH_PREDICT_FALLBACK_SHAPES",
    "_GRANULARITY_MAP",
    "_SPLIT_COL",
    "_VERTEX_ACCELERATOR_MAP",
    "AutoMLModelPlan",
    "_as_int",
    "_batch_predict_with_fallback",
    "_drop_bq_tables",
    "_execute_automl_fit_and_predict",
    "_extract_prediction_value_and_bounds",
    "_extract_step_explanation",
    "_find_reusable_pipeline_artifacts",
    "_future_dates",
    "_is_batch_predict_stockout",
    "_parse_json_or_dict",
    "_stage_dataframe_to_bq",
    "_start_stage1_trial_cap_watcher",
    "_to_seq",
    "build_automl_column_specs",
    "compile_tabular_workflow_spec",
    "execute_automl_model_cells",
    "extract_pipeline_artifacts",
    "map_freq_to_granularity",
    "parse_batch_predictions_and_explanations",
    "plan_automl_model",
    "prepare_inference_panel",
    "prepare_training_panel",
    "resolve_prior_tuning_artifact_uri",
    "resolve_quantiles",
    "run",
    "training_job_class",
    "training_job_kwargs",
    "training_run_kwargs",
]
