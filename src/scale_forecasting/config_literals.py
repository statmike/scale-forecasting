"""Pure Layer-0 vocabulary literals, regexes, and metric arm lookup for RunConfig."""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator

# Built-in squared-error metrics whose Bayes-optimal point forecast is the mean,
# kept as a pure leaf frozenset so `corrected_arm_for` never suffers a cold-import
# bug before `metrics/__init__.py` has registered plugins.
MEAN_OPTIMAL_METRICS: frozenset[str] = frozenset({"rmse", "mse", "rmsse", "msse", "r2"})


# What `DataConfig` lets into a backticked BigQuery identifier (see its docstring).
_BQ_COLUMN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,299}")
_BQ_TABLE_PATH_RE = re.compile(r"[A-Za-z0-9_\-]+(\.[A-Za-z0-9_\-]+){0,2}")

# --- shared vocabularies -------------------------------------------------------


def _registered_metric(value: str) -> str:
    """Accept any metric name the metric registry knows, and no other."""
    from .metrics import METRIC_NAMES

    if value not in METRIC_NAMES:
        raise ValueError(f"unknown decision_metric '{value}'; available: {', '.join(METRIC_NAMES)}")
    return value


# The decision metric: any metric the `metrics/` registry has, checked at config-validation time.
#
# This used to be a hand-written `Literal` of the fifteen built-ins, which meant that adding a
# metric to a deployment meant editing this module as well as writing the metric. The registry is
# the one source of truth now — `metrics.METRIC_NAMES` — and `registry.rows.METRIC_COLUMNS`, the
# `forecast_metadata` DDL and the Storage Write API spec are all generated from the same tuple.
#
# **Widening it costs no `run_id`.** The digest hashes dumped *values*, never the schema, and
# `"wape"` dumps as `"wape"` whether the field is a `Literal` or a validated `str` — so this change
# moved no id, and neither does adding a metric. Re-ordering `METRIC_NAMES` would still move every
# metric column, which is why additions go at the tail.
DecisionMetric = Annotated[str, AfterValidator(_registered_metric)]


def corrected_arm_for(decision_metric: str) -> str:
    """Which *corrected* point-forecast arm a decision metric implies — `"mean"` or `"median"`.

    A metric whose loss is quadratic in the error is minimised by the **mean**; everything that is
    absolute-error-shaped, and every proper interval score, is minimised by the **median**. The
    pairing is a theorem, not a preference, so it is what a run falls back to whenever no
    measurement is available to do better.

    One rule, two callers. `calibration.select_arm` uses it under `point_forecast="auto"` to know
    which arm it is weighing `raw` against; `RunConfig._normalize`'s warning about an explicit
    `median` under a squared-error metric is the same rule read the other way. Splitting it across
    those two would let a fleetwide judgement and a per-series selection disagree about what
    "corrected" means, which is the kind of drift nobody notices until a leaderboard reads oddly.

    **The answer is declared on the metric** (`BaseMetric.mean_optimal`), not held here as a list of
    names. It used to be a frozenset of four, which was correct for the fifteen shipped metrics and
    unreachable for a sixteenth: a deployment that adds a squared-error metric would have been given
    the median, silently and wrongly, with nowhere to say otherwise. An unregistered name still
    answers `"median"` — the same answer the frozenset gave it — so this reads identically for every
    caller that was ever correct.

    No longer what an unset `output.point_forecast` resolves to: with a backtest present the
    default is `auto`, which measures the choice per series rather than deducing it fleetwide. This
    function is what `auto` falls back to when a cell has nothing to measure.

    Says nothing about whether a backtest exists — that is the caller's guard.
    """
    if decision_metric in MEAN_OPTIMAL_METRICS:
        return "mean"
    from .metrics.base_metric import REGISTRY as _REGISTRY

    metric_cls = _REGISTRY.get(decision_metric)
    return "mean" if metric_cls is not None and metric_cls.mean_optimal else "median"


# Ensemble strategies. "Learned" strategies train on backtest OOF and
# therefore require backtesting to be ON; "calculated" ones work either way.
CALCULATED_STRATEGIES = frozenset(
    {"mean", "median", "inverse_error", "champion", "horizon_specialist"}
)
LEARNED_STRATEGIES = frozenset({"nnls", "ridge", "xgb"})
Strategy = Literal[
    "mean",
    "median",
    "inverse_error",
    "champion",
    "horizon_specialist",
    "nnls",
    "ridge",
    "xgb",
]

# Per-family compute vocabulary (kept as Literals to match python_runtime/spark_deps idiom).
# ``ComputeFamily`` mirrors ``models.base_model.Family`` *minus* "native": native models always run
# in BigQuery (their natural engine), so they are never given a per-family runtime choice.
ComputeFamily = Literal["statistical", "ml", "deep_learning", "automl"]
# The same vocabulary as a runtime tuple, so a ``str`` family can be checked against it.
COMPUTE_FAMILIES: tuple[ComputeFamily, ...] = ("statistical", "ml", "deep_learning", "automl")
# ``JobFamily`` is the identity vocabulary of a *job* in the run DAG: every model family that can
# launch a job (``ComputeFamily`` + "native", which runs in BigQuery) plus the downstream "ensemble"
# node. It is the ``family`` component of a job's deterministic id (see ``registry.ids``), one step
# broader than ``ComputeFamily`` since native and ensemble produce jobs but take no runtime choice.
JobFamily = Literal["statistical", "ml", "deep_learning", "automl", "native", "ensemble"]
Runtime = Literal["spark", "ray", "vertex", "gce", "gke", "vertex_automl"]
SparkMode = Literal["serverless", "cluster"]
GkeMode = Literal["job", "ray"]
RayMode = Literal["vertex", "gke"]
AutomlMode = Literal["tabular_workflow", "training_job"]
Hardware = Literal["cpu", "gpu"]

# What a `model_params` value may be. Deliberately narrow: the canonical config string is
# ``json.dumps(model_dump(mode="json"), sort_keys=True)`` and that string *is* the ``run_id``, so a
# value that does not round-trip through JSON either raises at digest time or hashes differently
# depending on who serialises it. Scalars and flat lists cover every per-model knob we have
# (``n_lags``, ``batch_size``, a SARIMAX ``order`` triple); a nested structure would fit the digest
# fine but is not needed, and leaving it out keeps the error message useful.
ModelParamScalar = bool | int | float | str | None
ModelParam = (
    ModelParamScalar | list[ModelParamScalar] | dict[str, list[int] | int | float | str | bool]
)


def _is_non_finite(value: Any) -> bool:
    """True for NaN and ±inf. Bools are ints to Python, so they are excluded explicitly."""
    return isinstance(value, float) and not math.isfinite(value)


def _as_compute_family(family: str) -> ComputeFamily:
    """``family`` as the `ComputeFamily` literal ``compute.families`` is keyed by.

    Callers hold a model's family as a plain ``str``; a name outside the vocabulary is a caller
    bug, and naming it beats resolving the flat defaults for a family that does not exist.
    """
    for known in COMPUTE_FAMILIES:
        if family == known:
            return known
    raise ValueError(f"unknown compute family {family!r}; expected one of {COMPUTE_FAMILIES}")


GpuType = Literal["T4", "L4", "A100", "A100_80GB"]
# What a series too short for the requested fold grid gets. Ordered by what each one gives up:
# folds, fold independence, training history, the series, the run.
ShortSeriesPolicy = Literal["adapt", "overlap", "shrink_train", "skip", "error"]
EnsembleMode = Literal["barrier", "microbatch"]
ProfileMode = Literal["off", "auto", "always"]
ProfileMeasure = Literal["off", "harvest", "controlled"]
# `compute.profile.source` is not a closed set: besides the three keywords it accepts any run_id,
# which is the whole point ("size this run like run X"). The keywords are named here so the
# validator and the resolver agree on them in one place.
PROFILE_SOURCE_KEYWORDS = ("none", "auto", "baseline")
_RUN_ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*-[0-9a-f]{12}$")


# --- nested config blocks ------------------------------------------------------


GridPolicy = Literal["strict", "fill_zero", "zero_fill", "ffill", "linear"]
OutlierPolicy = Literal["none", "winsorize", "interpolate", "flag", "stl_resid"]
ColdStartMethod = Literal[
    "auto",
    "analog_transfer",
    "bass_diffusion",
    "weibull_lifecycle",
    "arps_decline",
]
COLD_START_METHODS: tuple[str, ...] = (
    "auto",
    "analog_transfer",
    "bass_diffusion",
    "weibull_lifecycle",
    "arps_decline",
)
ColdStartMatching = Literal["auto", "attribute", "similarity", "hybrid"]
COLD_START_MATCHING_MODES: tuple[str, ...] = (
    "auto",
    "attribute",
    "similarity",
    "hybrid",
)
SimilarityMethod = Literal[
    "hybrid",
    "physics_attractor",
    "spectral_phase",
    "elastic_dtw",
    "minirocket",
    "structural_signature",
    "foundation_latent",
]
SIMILARITY_METHODS: tuple[str, ...] = (
    "hybrid",
    "physics_attractor",
    "spectral_phase",
    "elastic_dtw",
    "minirocket",
    "structural_signature",
    "foundation_latent",
)
CalibrationMethod = Literal["conformal", "aci", "aci_normalized"]
CALIBRATION_METHODS: tuple[str, ...] = ("conformal", "aci", "aci_normalized")
VALID_VARIANT_TAGS: frozenset[str] = frozenset(
    {
        "univariate",
        "cov_none",
        "cov_all",
        "cov_future_only",
        "cov_past_only",
        "cov_static_only",
        "cov_dynamic",
        "cov_future_static",
        "cov_past_static",
        "local",
        "global",
        "hybrid",
        "similarity_global",
        "transform_log1p",
        "transform_boxcox",
        "transform_clr",
        "transform_ilr",
        "transform_none",
        "direct",
        "recursive",
        "monotone",
        "cold_start",
        "similarity_cold_start",
        "analog_transfer",
        "bass_diffusion",
        "weibull_lifecycle",
        "arps_decline",
        "cold_start_arps",
        "aci",
        "aci_norm",
        "aci_normalized",
    }
)
AblationMode = Literal[
    "univariate",
    "cov_none",
    "cov_future_only",
    "cov_past_only",
    "cov_static_only",
    "cov_dynamic",
    "cov_future_static",
    "cov_past_static",
    "cov_all",
    "local",
    "global",
    "hybrid",
    "similarity_global",
    "local_univariate",
    "local_cov_none",
    "local_cov_future_only",
    "local_cov_past_only",
    "local_cov_static_only",
    "local_cov_dynamic",
    "local_cov_future_static",
    "local_cov_past_static",
    "local_cov_all",
    "global_univariate",
    "global_cov_none",
    "global_cov_future_only",
    "global_cov_past_only",
    "global_cov_static_only",
    "global_cov_dynamic",
    "global_cov_future_static",
    "global_cov_past_static",
    "global_cov_all",
    "hybrid_univariate",
    "hybrid_cov_none",
    "hybrid_cov_all",
]


IntegerRounding = Literal["none", "round", "ceil", "floor", "cumulative_round"]


VariantPolicy = Literal["all", "best_per_base_model", "primary_only"]


ReconciliationMethod = Literal[
    "bottom_up",
    "top_down",
    "middle_out",
    "ols",
    "wls_struct",
    "wls_var",
    "mint_shrink",
    "mint_nonneg",
    "cross_temporal_mint",
]
RECONCILIATION_METHODS = frozenset(
    {
        "bottom_up",
        "top_down",
        "middle_out",
        "ols",
        "wls_struct",
        "wls_var",
        "mint_shrink",
        "mint_nonneg",
        "cross_temporal_mint",
    }
)


# --- top-level config ----------------------------------------------------------


# Published JSON Schema URI for IDE/editor autocomplete and static validation. Accepted and stripped
# at `RunConfig` load time so adding `"$schema"` to any JSON config file never alters `model_dump()`
# or the content-addressed `run_id` digest.
RUN_CONFIG_SCHEMA_URI = (
    "https://statmike.github.io/scale-forecasting/schemas/run_config.schema.json"
)


VARIANT_FEATURE_META_KEYS: frozenset[str] = frozenset(
    {
        "covariate_mode",
        "transform",
        "simplex_sum",
        "exog",
        "future_covariates",
        "past_covariates",
        "static_covariates",
        "exog_lags",
        "holidays",
        "fourier",
        "level_shift",
        "trading_days",
        "monotonic_constraints",
        "holiday_window",
        "cold_start_transfer",
        "cold_start_min_obs",
        "cold_start_method",
        "cold_start_matching",
        "supersession_map",
        "degree_day_cols",
        "similarity_cluster_feature",
        "similarity_method",
        "similarity_n_clusters",
        "calibration_method",
        "aci_gamma",
    }
)
VARIANT_META_KEYS: frozenset[str] = VARIANT_FEATURE_META_KEYS | {"training_mode"}

CovProfile = Literal[
    "cov_none",
    "cov_future_only",
    "cov_past_only",
    "cov_static_only",
    "cov_dynamic",
    "cov_future_static",
    "cov_past_static",
    "cov_all",
]

VALID_COVARIATE_MODES: frozenset[str] = frozenset(
    {
        "univariate",
        "cov_none",
        "cov_future_only",
        "future_only",
        "xreg",
        "cov_past_only",
        "past_only",
        "cov_static_only",
        "static_only",
        "cov_dynamic",
        "dynamic_only",
        "cov_future_static",
        "cov_past_static",
        "cov_all",
        "all",
    }
)

VALID_ABLATION_MODES: frozenset[str] = frozenset(
    {
        "univariate",
        "cov_none",
        "cov_future_only",
        "cov_past_only",
        "cov_static_only",
        "cov_dynamic",
        "cov_future_static",
        "cov_past_static",
        "cov_all",
        "local",
        "global",
        "hybrid",
        "similarity_global",
        "local_univariate",
        "local_cov_none",
        "local_cov_future_only",
        "local_cov_past_only",
        "local_cov_static_only",
        "local_cov_dynamic",
        "local_cov_future_static",
        "local_cov_past_static",
        "local_cov_all",
        "global_univariate",
        "global_cov_none",
        "global_cov_future_only",
        "global_cov_past_only",
        "global_cov_static_only",
        "global_cov_dynamic",
        "global_cov_future_static",
        "global_cov_past_static",
        "global_cov_all",
        "hybrid_univariate",
        "hybrid_cov_none",
        "hybrid_cov_all",
    }
)

BQ_COLUMN_RE = _BQ_COLUMN_RE
BQ_TABLE_PATH_RE = _BQ_TABLE_PATH_RE
RUN_ID_RE = _RUN_ID_RE
is_non_finite = _is_non_finite
as_compute_family = _as_compute_family
