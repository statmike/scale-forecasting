"""Run monitoring, leaderboard evaluation, calibration, decomposition, and plotting subpackage."""

from __future__ import annotations

from .calibration import (
    assemble_calibration as _assemble_calibration,  # noqa: F401
)
from .calibration import (
    build_calibration_frames,
    calibration_report,
)
from .charts import (
    STATUS_COLORS as _STATUS_COLORS,  # noqa: F401
)
from .charts import (
    human_age as _human_age,  # noqa: F401
)
from .charts import (
    plot_attributions,
    plot_calibration,
    plot_ensemble_weights,
    plot_forecast_explanation,
    plot_forecasts_frame,
    plot_hierarchy_frame,
    plot_leaderboard,
    plot_metric_distribution,
    plot_progress,
)
from .charts import (
    pyplot as _pyplot,  # noqa: F401
)
from .charts import (
    reportable_verdicts as _reportable_verdicts,  # noqa: F401
)
from .decomposition import explain_forecast_frame
from .evaluation import (
    assemble_review as _assemble_review,  # noqa: F401
)
from .evaluation import (
    best_overall,
    best_per_family,
    ensemble_lift,
    review_run,
)
from .evaluation import (
    cohorts_by_model as _cohorts_by_model,  # noqa: F401
)
from .frames import (
    build_attributions_frame,
    build_cohorts_frame,
    build_ensemble_weights_frame,
    build_hierarchy_frame,
    build_leaderboard_frame,
    build_predictions_frame,
)
from .frames import (
    default_hierarchy_model as _default_hierarchy_model,  # noqa: F401
)
from .frames import (
    hierarchy_level_label as _hierarchy_level_label,  # noqa: F401
)
from .monitor import monitor_run
from .progress import (
    STATUS_FIELDS as _STATUS_FIELDS,  # noqa: F401
)
from .progress import (
    assemble_progress,
    family_of,
)
from .progress import (
    last_signal as _last_signal,  # noqa: F401
)
from .records import (
    ArmComparison,
    BacktestCohort,
    CalibrationReport,
    CoveragePoint,
    EnsembleLift,
    FamilyProgress,
    ModelReview,
    RunProgress,
    RunReview,
)
from .records import (
    family_rank as _family_rank,  # noqa: F401
)
from .records import (
    first_date as _first_date,  # noqa: F401
)
from .records import (
    num as _num,  # noqa: F401
)
from .records import (
    sort_key as _sort_key,  # noqa: F401
)

_assemble_progress = assemble_progress

__all__ = [
    "ArmComparison",
    "BacktestCohort",
    "CalibrationReport",
    "CoveragePoint",
    "EnsembleLift",
    "FamilyProgress",
    "ModelReview",
    "RunProgress",
    "RunReview",
    "assemble_progress",
    "best_overall",
    "best_per_family",
    "build_attributions_frame",
    "build_calibration_frames",
    "build_cohorts_frame",
    "build_ensemble_weights_frame",
    "build_hierarchy_frame",
    "build_leaderboard_frame",
    "build_predictions_frame",
    "calibration_report",
    "ensemble_lift",
    "explain_forecast_frame",
    "family_of",
    "monitor_run",
    "plot_attributions",
    "plot_calibration",
    "plot_ensemble_weights",
    "plot_forecast_explanation",
    "plot_forecasts_frame",
    "plot_hierarchy_frame",
    "plot_leaderboard",
    "plot_metric_distribution",
    "plot_progress",
    "review_run",
]
