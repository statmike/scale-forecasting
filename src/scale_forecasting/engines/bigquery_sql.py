"""Pure BigQuery SQL rendering for BQML ARIMA_PLUS and AI.FORECAST — thin facade."""

from __future__ import annotations

from .bq_sql.evaluation import (
    build_arima_coefficients_query,
    build_arima_evaluate_query,
    build_detect_anomalies_query,
    build_detect_change_points_query,
    build_eval_query,
    build_fold_create_statements,
    build_fold_drop_statements,
    build_history_query,
    build_series_count_query,
    build_series_ids_query,
    build_setup_statements,
    render_setup_sql,
)
from .bq_sql.identifiers import (
    CONFIDENCE_LEVEL as _CONFIDENCE_LEVEL,
)
from .bq_sql.identifiers import (
    FREQ_MAP as _FREQ_MAP,
)
from .bq_sql.identifiers import (
    MODEL_TYPE as _MODEL_TYPE,
)
from .bq_sql.identifiers import (
    POSTHOLIDAY_DAYS as _POSTHOLIDAY_DAYS,
)
from .bq_sql.identifiers import (
    PREHOLIDAY_DAYS as _PREHOLIDAY_DAYS,
)
from .bq_sql.identifiers import (
    cutoff_expr as _cutoff_expr,
)
from .bq_sql.identifiers import (
    fold_plan,
    quote_bq_ident,
    quote_sql_string,
    series_filter,
    snapshot_clause,
    validate_bq_ident,
)
from .bq_sql.identifiers import (
    freq_for as _freq,
)
from .bq_sql.inference import (
    PRED_COLS as _PRED_COLS,
)
from .bq_sql.inference import (
    PRED_COLS_EXPLAIN as _PRED_COLS_EXPLAIN,
)
from .bq_sql.inference import (
    build_explain_forecast_query,
    build_forecast_insert_sql,
)
from .bq_sql.inference import (
    explain_json_expr as _explain_json_expr,
)
from .bq_sql.inference import (
    forecast_source as _forecast_source,
)
from .bq_sql.inference import (
    sql_clamp_expr as _sql_clamp_expr,
)
from .bq_sql.inference import (
    timesfm_covariate_input_select as _timesfm_covariate_input_select,
)
from .bq_sql.inference import (
    timesfm_numeric_expr as _timesfm_numeric_expr,
)
from .bq_sql.training import (
    bqml_options,
    build_create_model_sql,
    build_custom_holiday_cte,
    timesfm_cov_cols,
    trained_horizon,
    xreg_cols,
)
from .bq_sql.training import (
    future_xreg_select as _future_xreg_select,
)
from .bq_sql.training import (
    render_option_value as _render_option_value,
)
from .bq_sql.training import (
    render_options as _render_options,
)
from .bq_sql.training import (
    train_window_where as _train_window_where,
)
from .bq_sql.training import (
    training_select as _training_select,
)

_series_filter = series_filter
_snapshot_clause = snapshot_clause
_xreg_cols = xreg_cols

__all__ = [
    "_CONFIDENCE_LEVEL",
    "_FREQ_MAP",
    "_MODEL_TYPE",
    "_POSTHOLIDAY_DAYS",
    "_PRED_COLS",
    "_PRED_COLS_EXPLAIN",
    "_PREHOLIDAY_DAYS",
    "_cutoff_expr",
    "_explain_json_expr",
    "_forecast_source",
    "_freq",
    "_future_xreg_select",
    "_render_option_value",
    "_render_options",
    "_series_filter",
    "_snapshot_clause",
    "_sql_clamp_expr",
    "_timesfm_covariate_input_select",
    "_timesfm_numeric_expr",
    "_train_window_where",
    "_training_select",
    "_xreg_cols",
    "bqml_options",
    "build_arima_coefficients_query",
    "build_arima_evaluate_query",
    "build_create_model_sql",
    "build_custom_holiday_cte",
    "build_detect_anomalies_query",
    "build_detect_change_points_query",
    "build_eval_query",
    "build_explain_forecast_query",
    "build_fold_create_statements",
    "build_fold_drop_statements",
    "build_forecast_insert_sql",
    "build_history_query",
    "build_series_count_query",
    "build_series_ids_query",
    "build_setup_statements",
    "fold_plan",
    "quote_bq_ident",
    "quote_sql_string",
    "render_setup_sql",
    "series_filter",
    "snapshot_clause",
    "timesfm_cov_cols",
    "trained_horizon",
    "validate_bq_ident",
    "xreg_cols",
]
