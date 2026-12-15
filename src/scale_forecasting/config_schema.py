"""Root ``RunConfig`` frozen Pydantic contract (Layer 2.5)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .config_blocks import (
    BacktestConfig,
    DataConfig,
    EnsembleConfig,
    FeaturesConfig,
    HierarchyConfig,
    HpoConfig,
    OutputConfig,
)
from .config_compute import (
    ComputeConfig,
    FamilyCompute,
    ResolvedFamilyCompute,
    resolve_vm_machine_type,
)
from .config_compute import (
    default_gpu_machine_type as _default_gpu_machine_type,
)
from .config_literals import (
    LEARNED_STRATEGIES,
    ModelParam,
    Runtime,
    corrected_arm_for,
)
from .config_literals import (
    as_compute_family as _as_compute_family,
)
from .config_literals import (
    is_non_finite as _is_non_finite,
)
from .errors import ConfigError, get_logger

_log = get_logger(__name__)


class RunConfig(BaseModel):
    """A complete, validated, frozen run specification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_name: str
    data: DataConfig
    python_runtime: Runtime = "spark"
    models: list[str] = Field(min_length=1)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    backtest: BacktestConfig = Field(default_factory=BacktestConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    hpo: HpoConfig = Field(default_factory=HpoConfig)
    ensemble: EnsembleConfig = Field(default_factory=EnsembleConfig)
    hierarchy: HierarchyConfig = Field(default_factory=HierarchyConfig)
    compute: ComputeConfig = Field(default_factory=ComputeConfig)
    # Per-model hyperparameters, keyed by model name: {"neuralprophet": {"n_lags": 28}}. The
    # declared home for *every* per-model knob, which is what keeps the next identity break small —
    # a new hyperparameter becomes a dict key rather than a schema field, and a dict key only moves
    # the ids of configs that actually set it.
    #
    # Read at all three places a model's params resolve — the cell (`worker._resolve_params`) and
    # both halves of HPO (each trial's objective and the returned winner, in `hpo.tune_model`) — so
    # a study tunes the same model the cell will fit. HPO wins on the keys its search space names;
    # an authored key the search does not touch survives untouched.
    #
    # Unknown model names are accepted *here* on purpose: validating them means importing the model
    # registry from this module, and eager model-stack imports on the submit path have broken a live
    # run before. `dag.check_model_params` does that check instead, from the paths that are about to
    # spend, where the registry is already loaded — that is also where a model gets to refuse a
    # block it cannot honour (`models.base_model.BaseModel.validate_params`).
    model_params: dict[str, dict[str, ModelParam]] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _strip_json_schema_key(cls, data: Any) -> Any:
        """Accept an optional JSON Schema ``$schema`` declaration without storing it on the model.

        Storing ``$schema`` as a field would include it in ``model_dump()`` and therefore either
        alter ``run_id`` digests or require a digest exclusion rule. Stripping it before validation
        lets any config carry ``"$schema"`` for IDE autocomplete while keeping ``model_dump()`` and
        ``run_id`` byte-identical to a config without it.
        """
        if isinstance(data, dict) and "$schema" in data:
            schema_val = data["$schema"]
            if not isinstance(schema_val, str) or not schema_val.strip():
                raise ValueError("$schema must be a non-empty string URI when provided")
            out = dict(data)
            out.pop("$schema", None)
            return out
        return data

    @field_validator("model_params")
    @classmethod
    def _model_params_survive_json(
        cls, value: dict[str, dict[str, ModelParam]]
    ) -> dict[str, dict[str, ModelParam]]:
        """Reject non-finite floats, which the type alias cannot exclude.

        ``float`` admits NaN and infinity, and ``json.dumps`` emits them as the bare tokens ``NaN``
        and ``Infinity``. Both are invalid JSON, so the digest string stops being something another
        reader can reproduce — and this string is the ``run_id``.
        """
        for model, params in value.items():
            for key, val in params.items():
                flat: list[Any]
                if isinstance(val, list):
                    flat = list(val)
                elif isinstance(val, dict):
                    flat = [
                        item
                        for sublist in val.values()
                        for item in (sublist if isinstance(sublist, list) else [sublist])
                    ]
                else:
                    flat = [val]
                bad = [v for v in flat if _is_non_finite(v)]
                if bad:
                    raise ValueError(
                        f"model_params.{model}.{key} contains {bad[0]!r}, which is not JSON. "
                        f"run_id is a digest of the serialized config, so a value that cannot "
                        f"round-trip through JSON cannot be part of one."
                    )
        return value

    @model_validator(mode="after")
    def _normalize(self) -> RunConfig:
        # A frozen model is mutated in place here via object.__setattr__ (the supported
        # pydantic-v2 pattern) so the validator returns `self`, not a copy.

        # 1. Duplicate models are almost certainly a mistake — fail clearly.
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"models contains duplicates: {self.models}")
        for m in self.models:
            if "@" in m:
                base, _, tag = m.partition("@")
                if not base.strip() or not tag.strip() or "@" in tag:
                    raise ValueError(
                        f"malformed model variant {m!r}; expected '<base_model>@<tag>'"
                    )

        # 1a. Normalize the `arima_plus_xreg` alias to `arima_plus@xreg` (and when paired with
        #     `arima_plus` in `models`, pin `arima_plus` to univariate `ARIMA_PLUS` so both
        #     univariate and multivariate BigQuery ARIMA models can be compared side-by-side).
        has_xreg_alias = any(
            m == "arima_plus_xreg" or m.startswith("arima_plus_xreg@") for m in self.models
        ) or ("arima_plus_xreg" in self.model_params)
        has_both_arima_and_xreg = "arima_plus" in self.models and (
            "arima_plus_xreg" in self.models or "arima_plus@xreg" in self.models
        )
        if has_xreg_alias or has_both_arima_and_xreg:
            norm_models: list[str] = []
            for m in self.models:
                if m == "arima_plus_xreg":
                    norm_models.append("arima_plus@xreg")
                elif m.startswith("arima_plus_xreg@"):
                    norm_models.append("arima_plus@" + m.split("@", 1)[1])
                else:
                    norm_models.append(m)
            if len(set(norm_models)) != len(norm_models):
                raise ValueError(f"models contains duplicates after normalization: {norm_models}")
            norm_params: dict[str, dict[str, Any]] = {
                k: dict(v) for k, v in self.model_params.items()
            }
            if "arima_plus_xreg" in norm_params:
                xreg_p = norm_params.pop("arima_plus_xreg")
                merged_xreg = {**xreg_p, **norm_params.get("arima_plus@xreg", {})}
                norm_params["arima_plus@xreg"] = merged_xreg
            if "arima_plus" in norm_models and "arima_plus@xreg" in norm_models:
                ap_params = dict(norm_params.get("arima_plus", {}))
                if not any(k in ap_params for k in ("covariate_mode", "exog", "future_covariates")):
                    ap_params["covariate_mode"] = "univariate"
                    norm_params["arima_plus"] = ap_params
            object.__setattr__(self, "models", norm_models)
            object.__setattr__(self, "model_params", norm_params)

        if "arima_plus@xreg" in self.models:
            from .features.model_variants import resolve_model_variant

            try:
                resolve_model_variant(self, "arima_plus@xreg")
            except ConfigError as e:
                raise ValueError(str(e)) from e

        # 1a-bis. Normalize the `bq_timesfm` clarity alias to `timesfm` so configurations can
        #         explicitly distinguish BigQuery AI.FORECAST (`bq_timesfm` / `timesfm`) from
        #         PyTorch `timesfm_torch` while preserving identical `run_id` digests.
        has_bq_timesfm_alias = any(
            m == "bq_timesfm" or m.startswith("bq_timesfm@") for m in self.models
        ) or any(k == "bq_timesfm" or k.startswith("bq_timesfm@") for k in self.model_params)
        has_bq_timesfm_alias = has_bq_timesfm_alias or any(
            m == "bq_timesfm" or m.startswith("bq_timesfm@") for m in self.features.ablation_models
        )
        if has_bq_timesfm_alias:
            if any(
                m == "bq_timesfm" or m.startswith("bq_timesfm@")
                for m in self.features.ablation_models
            ):
                tf_abl = [
                    "timesfm"
                    if m == "bq_timesfm"
                    else ("timesfm@" + m.split("@", 1)[1] if m.startswith("bq_timesfm@") else m)
                    for m in self.features.ablation_models
                ]
                object.__setattr__(
                    self,
                    "features",
                    self.features.model_copy(update={"ablation_models": tf_abl}),
                )
            tf_models: list[str] = []
            for m in self.models:
                if m == "bq_timesfm":
                    tf_models.append("timesfm")
                elif m.startswith("bq_timesfm@"):
                    tf_models.append("timesfm@" + m.split("@", 1)[1])
                else:
                    tf_models.append(m)
            if len(set(tf_models)) != len(tf_models):
                raise ValueError(f"models contains duplicates after normalization: {tf_models}")
            tf_params: dict[str, dict[str, Any]] = {}
            for k, v in self.model_params.items():
                target_k = (
                    "timesfm"
                    if k == "bq_timesfm"
                    else ("timesfm@" + k.split("@", 1)[1] if k.startswith("bq_timesfm@") else k)
                )
                if target_k in tf_params:
                    tf_params[target_k] = {**tf_params[target_k], **dict(v)}
                else:
                    tf_params[target_k] = dict(v)
            object.__setattr__(self, "models", tf_models)
            object.__setattr__(self, "model_params", tf_params)

        # 1a-ter. Normalize the `ridge_lags` clarity alias to `regression_lags` across
        #         `models`, `model_params`, and `features.ablation_models`.
        has_ridge_alias = (
            any(m == "ridge_lags" or m.startswith("ridge_lags@") for m in self.models)
            or any(k == "ridge_lags" or k.startswith("ridge_lags@") for k in self.model_params)
            or any(
                m == "ridge_lags" or m.startswith("ridge_lags@")
                for m in self.features.ablation_models
            )
        )
        if has_ridge_alias:
            rl_models: list[str] = []
            for m in self.models:
                if m == "ridge_lags":
                    rl_models.append("regression_lags")
                elif m.startswith("ridge_lags@"):
                    rl_models.append("regression_lags@" + m.split("@", 1)[1])
                else:
                    rl_models.append(m)
            if len(set(rl_models)) != len(rl_models):
                raise ValueError(f"models contains duplicates after normalization: {rl_models}")
            rl_params: dict[str, dict[str, Any]] = {}
            for k, v in self.model_params.items():
                target_k = (
                    "regression_lags"
                    if k == "ridge_lags"
                    else (
                        "regression_lags@" + k.split("@", 1)[1]
                        if k.startswith("ridge_lags@")
                        else k
                    )
                )
                if target_k in rl_params:
                    rl_params[target_k] = {**rl_params[target_k], **dict(v)}
                else:
                    rl_params[target_k] = dict(v)
            if any(
                m == "ridge_lags" or m.startswith("ridge_lags@")
                for m in self.features.ablation_models
            ):
                rl_abl = [
                    "regression_lags"
                    if m == "ridge_lags"
                    else (
                        "regression_lags@" + m.split("@", 1)[1]
                        if m.startswith("ridge_lags@")
                        else m
                    )
                    for m in self.features.ablation_models
                ]
                object.__setattr__(
                    self,
                    "features",
                    self.features.model_copy(update={"ablation_models": rl_abl}),
                )
            object.__setattr__(self, "models", rl_models)
            object.__setattr__(self, "model_params", rl_params)

        # 1b. Expand config-driven univariate baselines and ablation ladders when requested.
        if (
            self.features.include_univariate_baselines
            or self.features.ablation_modes
            or self.features.ablation_models
        ):
            from .features.model_variants import expand_model_variants

            try:
                exp_models, exp_params = expand_model_variants(self)
            except ConfigError as e:
                raise ValueError(str(e)) from e
            object.__setattr__(self, "models", exp_models)
            object.__setattr__(self, "model_params", exp_params)

        # 2. HPO tunes on the backtest folds (decision_metric), so it needs backtesting ON.
        #    Fail fast at load rather than deep in an engine (a run with nothing to optimize).
        if self.hpo.enabled and not self.backtest.enabled:
            raise ValueError(
                "hpo.enabled requires backtest.enabled: HPO optimizes the backtest "
                "decision_metric, so there is nothing to tune with backtesting off."
            )

        # 3. Learned ensembles need backtest OOF. If backtest is OFF, drop them with a
        #    warning rather than failing the whole run — so the normalized
        #    config that lands in the registry honestly reflects what will run.
        if self.ensemble.enabled and not self.backtest.enabled:
            learned = [s for s in self.ensemble.strategies if s in LEARNED_STRATEGIES]
            if learned:
                kept = [s for s in self.ensemble.strategies if s not in LEARNED_STRATEGIES]
                _log.warning(
                    "Dropping learned ensemble strategies %s: they require backtest.enabled=true. "
                    "Keeping %s.",
                    learned,
                    kept,
                )
                object.__setattr__(
                    self, "ensemble", self.ensemble.model_copy(update={"strategies": kept})
                )

        # 3b. Resolve the point-forecast arm from the decision metric, so `yhat` and the metric it
        #     is judged on cannot disagree. The median minimises absolute error and the mean
        #     minimises squared error; shipping a median point forecast to a user scored on RMSE
        #     is a mismatch nothing used to mention. Resolved here rather than read lazily so the
        #     serialized config carries the concrete arm — the run_id then records what was
        #     actually computed, not an instruction to go and decide later.
        #
        #     `auto` is the exception, and deliberately so: its resolution is per series+model, so
        #     there is no single arm to write down here. It stays in the serialized config, which
        #     means the run_id records "selection was requested" — the right thing to record, since
        #     two runs that both selected per series are the same run even if the cells chose
        #     differently.
        if self.output.point_forecast is None:
            # A backtest earns `auto`: every series has held-out folds, so the arm can be chosen
            # per series+model from what actually scored better rather than assigned fleetwide from
            # the metric. Measured at 3 folds over ten models, fleet RMSE 28.77 against 30.54 for
            # the fleetwide rule — and the fleetwide rule's `mean` was worse there than applying no
            # correction at all (30.05), which is the case that decided this. MAE moved the same
            # way, 18.75 against 19.32. `corrected_arm_for` still resolves an explicit request; it
            # is no longer what an unset field falls back to.
            #
            # Without a backtest there is nothing to select from, and the mean shift does not exist
            # off-fold, so the honest resolution stays the model's own correction.
            resolved = "auto" if self.backtest.enabled else "median"
            object.__setattr__(
                self, "output", self.output.model_copy(update={"point_forecast": resolved})
            )
        elif self.output.point_forecast == "mean" and not self.backtest.enabled:
            raise ValueError(
                "output.point_forecast='mean' requires backtest.enabled: the mean residual shift "
                "is estimated from out-of-fold residuals, and there is no in-sample equivalent. "
                "Use 'median' (the model's own correction) or 'raw' (no correction)."
            )
        elif self.output.point_forecast == "auto" and not self.backtest.enabled:
            raise ValueError(
                "output.point_forecast='auto' requires backtest.enabled: the arm is chosen from "
                "each series' own held-out folds, and without a backtest there are none to choose "
                "from. Use 'median' (the model's own correction) or 'raw' (no correction)."
            )
        elif self.output.point_forecast == "median" and (
            corrected_arm_for(self.backtest.decision_metric) == "mean"
        ):
            _log.warning(
                "output.point_forecast='median' with decision_metric=%r: the median minimises "
                "absolute error while %r penalises squared error, so the shipped point forecast "
                "is not the one the leaderboard rewards. 'mean' is the coherent pair.",
                self.backtest.decision_metric,
                self.backtest.decision_metric,
            )

        # 4. Harden every per-family compute override by resolving it now, so an incoherent
        #    combination the per-block validator can't see (e.g. a T4 GPU inherited onto Dataproc
        #    Serverless) fails at load rather than at submit. Resolution is pure; the DAG
        #    orchestrator reuses the same resolver, so a validated config needs no re-check.
        from .errors import ModelError
        from .models import get_model

        active_fams: list[str] = []
        for m in self.models:
            try:
                model_fam = get_model(m).family
            except (ConfigError, ModelError):
                continue
            if model_fam != "native":
                active_fams.append(model_fam)
        fams_to_check = tuple(dict.fromkeys([*self.compute.families, *active_fams])) or (
            "statistical",
        )
        for check_fam in fams_to_check:
            self.resolve_family_compute(check_fam)

        return self

    @model_validator(mode="after")
    def _check_horizon_linkage(self) -> RunConfig:
        """Two horizons live in one config, and nothing used to say when they may differ.

        ``data.horizon`` is how far the shipped forecast reaches. ``backtest.horizon`` is how far
        each fold predicts before it is scored. They are independent fields answering different
        questions, so a config can set them apart on purpose — but almost every config that does
        so did it by editing one and forgetting the other, and being ranked on a horizon you do
        not ship is worth saying out loud.

        **This warns and never raises**, which is the second answer to this question rather than
        the first. The plan called for refusing a run whose folds out-asked a BigQuery-native
        model's trained horizon, because ``ML.FORECAST`` cannot exceed the horizon baked in at
        ``CREATE MODEL`` time. Refusing would have been validating around a bug: the fold model was
        being trained at ``data.horizon`` while its own fold asked for ``gap + backtest.horizon``,
        so an embargo broke a native run even with the two horizons matched exactly. That is fixed
        where it belonged, in `engines.bigquery_sql.trained_horizon` — every model is now created
        for precisely what it will be asked — and with the error impossible by construction, a
        raise here would only forbid configs that work.

        This validator never rewrites either field. The run_id is a digest taken after
        ``_normalize``, so a config that silently repaired itself here would move its own identity
        and land in the registry describing a run nobody asked for.
        """
        if not self.backtest.enabled or self.backtest.horizon == self.data.horizon:
            return self

        _log.warning(
            "backtest.horizon=%d and data.horizon=%d differ: every fold is scored over %d steps "
            "while the forecast this run ships reaches %d, so the leaderboard ranks models on a "
            "horizon the run never delivers. Set the two equal unless the difference is "
            "deliberate.",
            self.backtest.horizon,
            self.data.horizon,
            self.backtest.horizon,
            self.data.horizon,
        )
        return self

    @model_validator(mode="after")
    def _check_decision_metric_is_computable(self) -> RunConfig:
        """Say at plan time when the chosen ``decision_metric`` will read NaN, and why.

        Every metric is NaN-safe by design — an undefined metric is a NaN cell, never an error —
        and that is the right behaviour for one odd series. It is the wrong *discovery* mechanism
        for a whole run: a metric that is undefined for every cell produces an empty leaderboard
        column and no explanation, and the operator's next move is to re-run something expensive
        while they work out why.

        So this reads the metric's own ``needs_*`` declarations against the config and warns on the
        two combinations that are undefined for structural reasons rather than data ones. **It
        warns and never raises**, because both are legal configs that someone may want for the rest
        of the panel — the metric is still computed for every other row, and only the ranking column
        is affected.

        It rewrites nothing. The ``run_id`` is a digest taken after ``_normalize``, so a config that
        repaired itself here would land in the registry describing a run nobody asked for.
        """
        from .metrics import get_metric
        from .seasonality import seasonal_period

        # Nothing is scored at all without a backtest, so no single metric is the thing to name;
        # `output.point_forecast` and `hpo.enabled` already refuse the settings that depend on one.
        if not self.backtest.enabled:
            return self

        name = self.backtest.decision_metric
        metric = get_metric(name)

        # 1. Ensembles are scored on blended out-of-fold predictions, which carry a point forecast
        #    and no band (`ensemble_run` passes no bounds). Base models keep their intervals, so
        #    `inverse_error` weighting and pruning are unaffected — what goes missing is the
        #    ensemble's own score, i.e. the number that answers "did blending help?".
        if metric.needs_intervals and self.ensemble.enabled:
            _log.warning(
                "decision_metric=%r needs prediction intervals and the ensemble's out-of-fold "
                "predictions carry none, so every ensemble row will score NaN on it and the "
                "ensemble cannot be ranked against the base models. The base models are scored "
                "normally; pick a point-forecast metric to rank the whole leaderboard on one "
                "number.",
                name,
            )

        # 2. A seasonal-naive denominator needs a training window longer than one full cycle. Under
        #    `sliding` that window is the same width at every origin, so this is every fold of every
        #    series; under the expanding schemes the early folds are NaN and the later ones are not,
        #    which is arguably worse to discover from the data.
        if metric.needs_seasonal_period:
            period = seasonal_period(self.data.freq)
            width = self.backtest.window or self.backtest.min_train
            if width <= period:
                _log.warning(
                    "decision_metric=%r scores against a seasonal naive of %d steps (freq=%r) but "
                    "the shortest training window this backtest allows is %d observations, which "
                    "is not longer than one cycle — the metric is undefined there. Raise "
                    "backtest.%s above %d.",
                    name,
                    period,
                    self.data.freq,
                    width,
                    "window" if self.backtest.window else "min_train",
                    period,
                )

        return self

    def resolve_family_compute(self, family: str) -> ResolvedFamilyCompute:
        """Resolve one family's effective compute by layering its override on the flat defaults.

        Pure and deterministic — the single resolver the DAG orchestrator also uses, so a config
        validated at load needs no re-check at submit. ``family`` is a compute family
        (``statistical``/``ml``/``deep_learning``/``automl``); ``native`` has no compute choice (it
        always runs in BigQuery) and raises. Resolution rules for unset override fields:

        * ``runtime`` → ``python_runtime`` (or ``"vertex_automl"`` for ``automl``).
        * ``hardware`` → ``gpu`` only for ``deep_learning`` and ``automl`` (when
          ``compute.use_gpu`` or an explicit override); every other family is ``cpu``.
        * Spark: ``spark_mode`` → ``serverless``; ``spark_cluster_name`` applies only under
          ``cluster``. On ``ray``, ``vertex``, ``gce``, ``gke``, and ``vertex_automl`` both are
          ``None``.
        * GKE & Ray modes: ``gke_mode`` → ``compute.gke_mode`` (``"job"`` | ``"ray"``) on ``gke``;
          ``ray_mode`` → ``compute.ray_mode`` (``"vertex"`` | ``"gke"``) on ``ray`` (or ``"gke"``
          when ``runtime == "gke"`` and ``gke_mode == "ray"``).
        * AutoML mode: ``automl_mode`` → ``compute.automl_mode`` (``"tabular_workflow"`` |
          ``"training_job"``) on ``vertex_automl``.
        * ``gpu_type`` (when ``hardware == "gpu"``) → the flat ``compute.gpu_type``, but **forced to
          L4** on Dataproc Serverless (no T4/A100 there). Inheriting T4/A100 on Serverless raises.
        * ``machine_type`` → ``compute.machine_type`` (auto-resolved via `resolve_vm_machine_type`
          from ``(hardware, gpu_type, accelerator_count)`` on ``vertex``/``gce``/``gke`` ``job``, or
          when explicitly set on ``ray``/``spark`` ``cluster``/``gke`` ``ray``/``vertex_automl``);
          ``workers`` → ``compute.workers`` on ``vertex`` and ``gke`` ``job``, ``1`` on ``gce``, or
          the family override when set on ``ray``/``spark``/``vertex_automl``; ``min_workers`` /
          ``max_workers`` apply on autoscaling runtimes (``ray``/``spark``/``gke`` ``ray``/
          ``vertex_automl``).
        """
        if family == "native":
            raise ValueError(
                "native models always run in BigQuery; they have no per-family compute"
            )
        ov = self.compute.families.get(_as_compute_family(family)) or FamilyCompute()
        if family == "automl":
            runtime = ov.runtime or "vertex_automl"
            if runtime != "vertex_automl":
                raise ValueError(
                    f"family 'automl' models require runtime='vertex_automl' (got {runtime!r})"
                )
        else:
            runtime = ov.runtime or self.python_runtime
            if runtime == "vertex_automl":
                raise ValueError(
                    f"family '{family}' cannot run on runtime='vertex_automl'; "
                    f"set compute.families.{family}.runtime or use "
                    "python_runtime='spark'/'ray'/'vertex'/'gce'/'gke'"
                )

        if family in ("deep_learning", "automl"):
            hardware = ov.hardware or ("gpu" if self.compute.use_gpu else "cpu")
        else:
            hardware = "cpu"

        if runtime == "spark":
            spark_mode = ov.spark_mode or "serverless"
            spark_cluster_name = ov.spark_cluster_name if spark_mode == "cluster" else None
        else:
            if ov.spark_mode is not None or ov.spark_cluster_name is not None:
                raise ValueError(
                    f"family '{family}': spark_mode/spark_cluster_name require runtime='spark' "
                    f"(got {runtime!r})"
                )
            spark_mode = None
            spark_cluster_name = None

        gke_mode: str | None = None
        gke_cluster_name: str | None = None
        ray_mode: str | None = None
        automl_mode: str | None = None
        if runtime == "gke":
            if ov.ray_mode is not None:
                raise ValueError(
                    f"family '{family}': ray_mode requires runtime='ray' (got {runtime!r}); "
                    "use gke_mode='ray' instead"
                )
            if ov.automl_mode is not None:
                raise ValueError(
                    f"family '{family}': automl_mode requires runtime='vertex_automl' "
                    f"(got {runtime!r})"
                )
            gke_mode = ov.gke_mode or self.compute.gke_mode
            gke_cluster_name = ov.gke_cluster_name or self.compute.gke_cluster_name
            ray_mode = "gke" if gke_mode == "ray" else None
        elif runtime == "ray":
            if ov.gke_mode is not None:
                raise ValueError(
                    f"family '{family}': gke_mode requires runtime='gke' (got {runtime!r}); "
                    "use ray_mode='gke' instead"
                )
            if ov.automl_mode is not None:
                raise ValueError(
                    f"family '{family}': automl_mode requires runtime='vertex_automl' "
                    f"(got {runtime!r})"
                )
            ray_mode = ov.ray_mode or self.compute.ray_mode
            if ray_mode == "gke":
                gke_mode = "ray"
                gke_cluster_name = (
                    ov.gke_cluster_name
                    or self.compute.gke_cluster_name
                    or self.compute.ray_cluster_name
                )
            elif ov.gke_cluster_name is not None:
                raise ValueError(
                    f"family '{family}': gke_cluster_name requires runtime='gke' or ray_mode='gke'"
                )
        elif runtime == "vertex_automl":
            if ov.gke_mode is not None or ov.gke_cluster_name is not None:
                raise ValueError(
                    f"family '{family}': gke_mode/gke_cluster_name require runtime='gke' "
                    f"(got {runtime!r})"
                )
            if ov.ray_mode is not None:
                raise ValueError(
                    f"family '{family}': ray_mode requires runtime='ray' (got {runtime!r})"
                )
            automl_mode = ov.automl_mode or self.compute.automl_mode
        else:
            if ov.gke_mode is not None or ov.gke_cluster_name is not None:
                raise ValueError(
                    f"family '{family}': gke_mode/gke_cluster_name require runtime='gke' "
                    f"(got {runtime!r})"
                )
            if ov.ray_mode is not None:
                raise ValueError(
                    f"family '{family}': ray_mode requires runtime='ray' (got {runtime!r})"
                )
            if ov.automl_mode is not None:
                raise ValueError(
                    f"family '{family}': automl_mode requires runtime='vertex_automl' "
                    f"(got {runtime!r})"
                )

        gpu_type: str | None
        accelerator_count: int
        if hardware == "gpu":
            if runtime == "spark" and spark_mode == "serverless":
                if ov.gpu_type in ("T4", "A100", "A100_80GB"):
                    raise ValueError(
                        f"family '{family}': Dataproc Serverless supports L4 only, not "
                        f"{ov.gpu_type}; use spark_mode='cluster' or "
                        "runtime='ray'/'vertex'/'gce'/'gke'"
                    )
                gpu_type = "L4"
            else:
                gpu_type = ov.gpu_type or self.compute.gpu_type
            accelerator_count = ov.accelerator_count or self.compute.accelerator_count
            _default_gpu_machine_type(gpu_type, accelerator_count)
        else:
            if ov.accelerator_count is not None:
                raise ValueError(
                    f"family '{family}': accelerator_count requires hardware='gpu' "
                    f"(got hardware={hardware!r})"
                )
            gpu_type = None
            accelerator_count = 0

        # ``None`` on the autoscaling runtimes means "no fixed pool" — the ceiling is max_workers.
        workers: int | None
        min_workers: int | None = None
        max_workers: int | None = None
        if runtime in ("vertex", "gce") or (runtime == "gke" and gke_mode == "job"):
            if (
                ov.min_workers is not None
                or ov.max_workers is not None
                or (
                    ov.runtime is None
                    and (
                        self.compute.min_workers is not None or self.compute.max_workers is not None
                    )
                )
            ):
                raise ValueError(
                    f"family '{family}': min_workers/max_workers are only supported on "
                    f"autoscaling runtimes ('ray' or 'spark'), not {runtime!r}; use 'workers'"
                )
            machine_type = resolve_vm_machine_type(
                hardware,
                gpu_type,
                self.compute.machine_type,
                ov.machine_type,
                accelerator_count=accelerator_count if hardware == "gpu" else 1,
            )
            if runtime == "gce":
                eff_gce_workers = ov.workers if ov.workers is not None else self.compute.workers
                if eff_gce_workers > 1:
                    raise ValueError(
                        f"family '{family}': runtime='gce' supports single-VM execution only "
                        "(workers=1); use runtime='vertex' or runtime='gke' for multi-worker pools"
                    )
                workers = 1
            else:
                workers = ov.workers or self.compute.workers
        else:
            if runtime == "spark" and spark_mode == "serverless" and ov.machine_type is not None:
                raise ValueError(
                    f"family '{family}': Dataproc Serverless does not use VM machine_type; "
                    "use spark_mode='cluster' or runtime='vertex'/'gce'/'gke'/'ray'"
                )
            if ov.machine_type is not None or (
                self.compute.machine_type != "auto"
                and not (runtime == "spark" and spark_mode == "serverless")
            ):
                machine_type = resolve_vm_machine_type(
                    hardware,
                    gpu_type,
                    self.compute.machine_type,
                    ov.machine_type,
                    accelerator_count=accelerator_count if hardware == "gpu" else 1,
                )
            else:
                machine_type = None
            workers = ov.workers
            min_workers = ov.min_workers if ov.min_workers is not None else self.compute.min_workers
            max_workers = ov.max_workers if ov.max_workers is not None else self.compute.max_workers
            if min_workers is not None and max_workers is not None and min_workers > max_workers:
                raise ValueError(
                    f"family '{family}': min_workers ({min_workers}) cannot exceed "
                    f"max_workers ({max_workers})"
                )

        return ResolvedFamilyCompute(
            family=family,
            runtime=runtime,
            spark_mode=spark_mode,
            spark_cluster_name=spark_cluster_name,
            hardware=hardware,
            gpu_type=gpu_type,
            machine_type=machine_type,
            workers=workers,
            min_workers=min_workers,
            max_workers=max_workers,
            accelerator_count=accelerator_count,
            gke_mode=gke_mode,
            gke_cluster_name=gke_cluster_name,
            ray_mode=ray_mode,
            automl_mode=automl_mode,
        )

    @property
    def max_horizon(self) -> int:
        """The largest horizon any ``predict`` call in this run will be asked for.

        Two different horizons exist in a config and it is easy to reach for the wrong one. The
        forward forecast uses ``data.horizon``; every backtest fold predicts ``backtest.horizon``,
        which may be larger. Anything sizing itself against "the horizon" — a params validator
        refusing a model that cannot emit enough steps, a context handed to a model — has to mean
        the larger of the two, because the run will ask for both. A property rather than a field:
        it is derived, so it stays out of ``model_dump`` and no ``run_id`` moves.

        **The embargo counts, and leaving it out was a bug.** A fold's model stops at ``train_end``
        while its validation window starts ``gap`` observations later, so the model has to forecast
        across the embargo before it reaches anything that gets scored: the Python fold asks for
        ``gap + val_size`` steps and throws the first ``gap`` away, and the BigQuery fold asks its
        ``ML.FORECAST`` for ``gap + backtest.horizon``. Both engines were
        already right; this number, which is supposed to describe them, was short by exactly
        ``gap``. What that cost: NeuralProphet emits exactly ``n_forecasts`` direct steps and does
        not recurse, so a ``gap=3`` run passed its params validator and then came up three steps
        short at the tail of every fold.
        """
        if not self.backtest.enabled:
            return self.data.horizon
        return max(self.data.horizon, self.backtest.gap + self.backtest.horizon)

    def with_series_limit(self, n_series: int | None) -> RunConfig:
        """Return a copy with ``data.series_limit`` overridden (``self`` if ``n_series`` is None).

        The scale knob every submit path shares (the 10 → 100 → 1k → 100k story). Because it
        changes the config, the copy yields a distinct ``run_id``, so each scale is its own
        queryable run.
        """
        if n_series is None:
            return self
        return self.model_copy(
            update={"data": self.data.model_copy(update={"series_limit": n_series})}
        )

    def with_available_models(self) -> RunConfig:
        """Return a copy with ``models`` filtered to those whose upstream packages are installed.

        Raises `ConfigError` if none of the requested models have their required packages
        installed in the current environment.
        """
        from .models import filter_available_models

        kept = filter_available_models(self.models)
        if not kept:
            raise ConfigError(
                f"none of the configured models ({list(self.models)}) have their required "
                f"packages installed in this environment"
            )
        if list(kept) == list(self.models):
            return self
        return self.model_copy(update={"models": kept})
