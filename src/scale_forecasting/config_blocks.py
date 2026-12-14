"""Core domain Pydantic config blocks (Data, Features, Backtest, Output, HPO, Ensemble, "
"Hierarchy)."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator

from .config_literals import (
    BQ_COLUMN_RE as _BQ_COLUMN_RE,
)
from .config_literals import (
    BQ_TABLE_PATH_RE as _BQ_TABLE_PATH_RE,
)
from .config_literals import (
    AblationMode,
    CalibrationMethod,
    ColdStartMatching,
    ColdStartMethod,
    DecisionMetric,
    GridPolicy,
    IntegerRounding,
    OutlierPolicy,
    ReconciliationMethod,
    ShortSeriesPolicy,
    SimilarityMethod,
    Strategy,
    VariantPolicy,
)
from .config_literals import (
    is_non_finite as _is_non_finite,
)
from .holiday_window import HolidayWindowConfig, coerce_holiday_window_config
from .monotonicity import validate_monotonic_constraints_map


def _validate_bq_columns(columns: list[str], field_name: str) -> list[str]:
    for col in columns:
        if not isinstance(col, str) or not _BQ_COLUMN_RE.fullmatch(col):
            raise ValueError(
                f"{field_name} contains invalid BigQuery column identifier {col!r}: "
                "must match [A-Za-z_][A-Za-z0-9_]{0,299}"
            )
    return columns


def _validate_optional_bq_column(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    if not _BQ_COLUMN_RE.fullmatch(value):
        raise ValueError(
            f"{field_name} must be a valid BigQuery column identifier "
            f"([A-Za-z_][A-Za-z0-9_]{{0,299}}), got {value!r}"
        )
    return value


class DataConfig(BaseModel):
    """Where the series come from and their shape.

    ``source_table`` and the three column names are written into BigQuery SQL inside backticks
    (``SELECT `{ts_id_col}` ... FROM `{source_table}```) by the sizing probes, the SDK, and the
    native engines. They are validated here, once, at config-load time rather than at each of
    those sites: a column must be a BigQuery column name (letter or underscore, then letters,
    digits, or underscores, at most 300 characters) and a table path may be ``table``,
    ``dataset.table``, or ``project.dataset.table`` (project ids may carry hyphens) — but neither
    may contain a backtick, whitespace, or a control character, which are the characters that could
    end the quoted identifier early. Validation adds no field, so it moves no ``run_id``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    source_table: str
    ts_id_col: str = "ts_id"
    date_col: str = "ds"
    target_col: str = "y"
    freq: str = "D"
    horizon: int = Field(default=28, gt=0)
    # None = use every series; an int subsets the shipped data to demo small→large
    # on the *same* series. Must be positive when set.
    series_limit: int | None = Field(default=None, gt=0)
    grid_policy: GridPolicy = "strict"
    trim_leading_zeros: bool = False
    # Optional explicit BigQuery table snapshot timestamp (epoch milliseconds) for time-travel
    # reproducibility and cross-run cell borrowing against a pinned table version.
    snapshot_millis: int | None = Field(default=None, gt=0)

    @field_validator("ts_id_col", "date_col", "target_col")
    @classmethod
    def _column_is_a_sql_identifier(cls, value: str, info: ValidationInfo) -> str:
        if not _BQ_COLUMN_RE.fullmatch(value):
            raise ValueError(
                f"data.{info.field_name} {value!r} is not a BigQuery column name "
                "(letter or underscore, then letters, digits, or underscores; <= 300 chars)"
            )
        return value

    @field_validator("source_table")
    @classmethod
    def _table_is_quotable(cls, value: str) -> str:
        if not _BQ_TABLE_PATH_RE.fullmatch(value):
            raise ValueError(
                f"data.source_table {value!r} must be `table`, `dataset.table`, or "
                "`project.dataset.table` with no backticks, whitespace, or control characters"
            )
        return value


class FeaturesConfig(BaseModel):
    """Optional feature engineering for the Python models.

    Defaults are conservative/generic (no transform, no holidays); the shipped
    ``example_config.json`` turns on holidays + log1p.

    **There is no ``lags`` field, and the reason is a design rule rather than an omission.**
    "Lag" means two different things, and only one of them can be built out here:

    - A lag of the **target** is only honest at predict time if the model rolls its own
      forecasts forward one step at a time. That is recursion, it belongs to the model, and
      the models that need it already own it — `_lag_forecaster` does it for ``lightgbm`` /
      ``xgboost`` / ``regression_lags``, and NeuralProphet does it behind ``n_lags``. A
      config cannot supply one, because nobody knows the future target; the removed field
      filled the horizon with a flat line at the last observation and handed the result to
      models that had fitted coefficients against real history.
    - A lag of a **covariate** is honest, because a covariate's future is as knowable as the
      covariate itself. No model in the suite lags one internally, so this is the gap that
      ``exog_lags`` fills.

    ``exog_lags`` maps an ``exog`` column to the lags to build from it: ``{"promo": [1, 7]}``
    adds ``promo_lag_1`` and ``promo_lag_7``. They are ordinary columns by the time any model
    sees them, so every ``supports_exog`` model can use them.

    Precedence, when the two rules ever meet: **the model wins.** A model that lags covariates
    internally sets ``lags_covariates_internally`` and is handed the unlagged columns only, so
    a covariate is never lagged twice. Every shipped model leaves that flag False today.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    holidays: list[str] = Field(default_factory=list)
    transform: Literal["none", "log1p", "boxcox", "clr", "ilr"] = "none"
    simplex_sum: float | None = Field(default=None, gt=0.0)
    exog: list[str] = Field(default_factory=list)
    static_covariates: list[str] = Field(default_factory=list)
    future_covariates: list[str] = Field(default_factory=list)
    past_covariates: list[str] = Field(default_factory=list)
    exog_lags: dict[str, list[int]] = Field(default_factory=dict)
    on_unsupported_covariates: Literal["fallback", "error"] = "fallback"
    fourier: bool = False
    level_shift: bool = False
    trading_days: bool = False
    censored_col: str | None = None
    outlier_policy: OutlierPolicy = "none"
    outlier_sigma: float = Field(default=3.5, gt=0.0)
    regime_routing: bool = False
    include_univariate_baselines: bool = False
    ablation_modes: list[AblationMode] = Field(default_factory=list)
    ablation_models: list[str] = Field(default_factory=list)
    monotonic_constraints: dict[str, Literal[-1, 0, 1]] = Field(default_factory=dict)
    holiday_window: HolidayWindowConfig | None = None
    cold_start_transfer: bool = False
    cold_start_min_obs: int = Field(default=14, ge=1)
    cold_start_method: ColdStartMethod = "auto"
    cold_start_matching: ColdStartMatching = "auto"
    supersession_map: dict[str, str] = Field(default_factory=dict)
    degree_day_cols: dict[str, float] = Field(default_factory=dict)
    similarity_cluster_feature: bool = False
    similarity_method: SimilarityMethod = "hybrid"
    similarity_n_clusters: int | Literal["auto"] = "auto"

    @field_validator("similarity_n_clusters", mode="before")
    @classmethod
    def _validate_similarity_n_clusters(cls, v: Any) -> int | Literal["auto"]:
        if v == "auto":
            return "auto"
        if isinstance(v, bool) or not isinstance(v, int) or v < 2:
            raise ValueError("features.similarity_n_clusters must be 'auto' or an integer >= 2.")
        return int(v)

    @field_validator("monotonic_constraints", mode="before")
    @classmethod
    def _validate_monotonic_constraints(cls, value: Any) -> dict[str, int]:
        return validate_monotonic_constraints_map(value)

    @field_validator("holiday_window", mode="before")
    @classmethod
    def _validate_holiday_window(cls, value: Any) -> HolidayWindowConfig | None:
        return coerce_holiday_window_config(value)

    @property
    def dynamic_covariates(self) -> list[str]:
        """Time-varying numeric covariates (`exog` + `future_covariates` + `past_covariates`),
        order-preserving and deduplicated."""
        return list(dict.fromkeys([*self.exog, *self.future_covariates, *self.past_covariates]))

    @property
    def known_future_covariates(self) -> list[str]:
        """Time-varying covariates known across the forecast horizon (`exog` + `future_covariates`),
        order-preserving and deduplicated."""
        return list(dict.fromkeys([*self.exog, *self.future_covariates]))

    @property
    def all_covariates(self) -> list[str]:
        """Every declared covariate column (`dynamic_covariates` + `static_covariates`),
        order-preserving and deduplicated."""
        return list(dict.fromkeys([*self.dynamic_covariates, *self.static_covariates]))

    @model_validator(mode="after")
    def _check_exog_lags(self) -> FeaturesConfig:
        """Reject a bad covariate declaration or ``exog_lags`` at load, not at the first cell.

        Every failure here is one a reader can fix by looking at their own config: overlapping
        covariate tiers, a column that was never declared, a lag that cannot be built, or a
        generated name that would quietly overwrite a column they asked for. Raising at load turns
        all of them into one message before a single worker starts.
        """
        future_set = set(self.future_covariates)
        past_set = set(self.past_covariates)
        if overlap_fp := sorted(future_set & past_set):
            raise ValueError(
                f"features.future_covariates and features.past_covariates overlap on "
                f"{overlap_fp} — a covariate is either known in the future or observed only in "
                f"history, not both"
            )
        declared = set(self.dynamic_covariates)
        static_set = set(self.static_covariates)
        if overlap_sd := sorted(static_set & declared):
            raise ValueError(
                f"features.static_covariates overlaps with dynamic covariates on {overlap_sd} — "
                f"a series-constant attribute cannot also be declared as a time-varying covariate"
            )
        all_declared = declared | static_set
        for name, lags in self.exog_lags.items():
            if name not in declared:
                raise ValueError(
                    f"features.exog_lags names '{name}', which is not in features.exog / "
                    f"future_covariates / past_covariates "
                    f"{sorted(declared)} — a lag can only be built from a declared covariate"
                )
            if not lags:
                raise ValueError(f"features.exog_lags['{name}'] is empty; drop the key instead")
            if len(set(lags)) != len(lags):
                raise ValueError(f"features.exog_lags['{name}'] repeats a lag: {lags}")
            for lag in lags:
                if lag <= 0:
                    raise ValueError(
                        f"features.exog_lags['{name}'] must be positive, got {lag} — "
                        f"a zero lag is the column itself and a negative one reads the future"
                    )
                if (built := f"{name}_lag_{lag}") in all_declared:
                    raise ValueError(
                        f"features.exog_lags would build '{built}', which is already a "
                        f"declared exog column; rename one of them"
                    )
        for name, base_temp in self.degree_day_cols.items():
            if name not in declared:
                raise ValueError(
                    f"features.degree_day_cols names '{name}', which is not in features.exog / "
                    f"future_covariates / past_covariates {sorted(declared)} — degree-day splines "
                    f"can only be built from a declared dynamic covariate"
                )
            if isinstance(base_temp, bool) or not math.isfinite(float(base_temp)):
                raise ValueError(
                    f"features.degree_day_cols['{name}'] must be a finite balance temperature, "
                    f"got {base_temp!r}"
                )
            for prefix in ("hdd", "cdd"):
                if (built_dd := f"{prefix}_{name}") in all_declared:
                    raise ValueError(
                        f"features.degree_day_cols would build '{built_dd}', which is already a "
                        f"declared covariate column; rename one of them"
                    )
        for succ_id, pred_id in self.supersession_map.items():
            s_clean = str(succ_id).strip()
            p_clean = str(pred_id).strip()
            if not s_clean or not p_clean:
                raise ValueError(
                    "features.supersession_map keys and values must be non-empty series IDs"
                )
            if s_clean == p_clean:
                raise ValueError(f"features.supersession_map cannot map '{s_clean}' to itself")
        if len(set(self.ablation_modes)) != len(self.ablation_modes):
            raise ValueError(f"features.ablation_modes contains duplicates: {self.ablation_modes}")
        if len(set(self.ablation_models)) != len(self.ablation_models):
            raise ValueError(
                f"features.ablation_models contains duplicates: {self.ablation_models}"
            )
        return self


class BacktestConfig(BaseModel):
    """Time-series cross-validation. Off by default (cheapest first run).

    Every field here is now honoured. The five that arrived ahead of the code that reads them —
    ``short_series``, ``min_folds``, ``min_train_floor``, ``gap`` and ``window`` — were declared in
    one commit because ``run_id`` is a digest of the whole config: adding a field moves every
    identity ever recorded, so landing them together cost one identity break instead of five.
    ``test_declared_ahead_fields.py`` holds the other half of that bargain: each field reaches
    the digest.

    ``short_series`` decides what happens to a series too short for the requested fold grid, and
    every branch of it is a different trade rather than a different amount of the same thing.
    ``adapt`` (the default) holds the geometry exactly and drops the **oldest** folds, so a short
    series is scored on the most recent window it can reach. ``overlap`` holds the fold *count* and
    shrinks the step to buy it, which means validation windows share observations and the per-fold
    scores stop being independent evidence. ``shrink_train`` holds the count and the step and lowers
    the training requirement instead, never past ``min_train_floor`` — which is why that field is
    required with this mode rather than optional. ``skip`` leaves any series short of the full grid
    unscored, so every series on the leaderboard was measured identically. ``error`` refuses the
    run outright; it is checked before any cell runs and never raises inside one, because a scoring
    shortfall must never cost a forecast. ``min_folds`` is the give-up floor the first three
    respect: a series that cannot reach it is left unscored rather than weakly scored.

    ``gap`` and ``window`` are also honoured. ``gap`` is an **embargo**: training stops ``gap``
    observations before the validation window starts, so ``train_end + gap == val_start`` and the
    fold measures a forecast issued with a reporting lag. It moves the training end, never the
    validation window — the folds of a ``gap=14`` run cover the same dates as the folds of a
    ``gap=0`` run, so the two are comparable — and it costs history, so a series may achieve fewer
    folds under it. ``window`` is the ``sliding`` scheme's training width, defaulting to
    ``min_train``, which frees ``min_train`` to mean only the feasibility floor. Both are mirrored
    into the BigQuery-native fold SQL, so the two engines score the same windows.

    ``scheme`` is the one that is fully honoured, and it decides *what a fold's score is a score
    of*. ``expanding`` and ``sliding`` refit at every origin, so a score is about a freshly-trained
    model. ``expanding_frozen`` fits once and then feeds the model the observations that arrive
    between origins with its parameters held fixed, which measures what refitting less often costs.
    ``expanding_stale`` fits once and never tells the model what happened next, which measures how
    fast it decays untouched — the only one of the three every model can answer identically, and so
    the one where a cross-model leaderboard is comparing like with like. Widening this Literal moves
    no existing ``run_id`` — the digest hashes dumped values, not the schema.

    ``control_arm`` is what lets a refit scheme answer the frozen schemes' question without becoming
    one. Both frozen schemes score a blind arm — one fit, walked forward untouched — beside their
    primary arm, and ``expanding`` and ``sliding`` did not, so the run most people actually make
    could not say what refitting was buying it. The arm costs one extra fit per *cell*, not per
    fold, plus a forecast, which is why it is affordable on the default path. On ``expanding_stale``
    it is refused rather than ignored: that scheme's primary arm already is the blind arm.
    See `backtest.BacktestOutcome` for what the two arms produce.

    One asymmetry worth knowing: ``short_series`` is a **Python-path** policy. The BigQuery-native
    models count their folds back from one global ``MAX(ds)`` rather than from each series' own last
    observation, so they have no per-series grid to adapt; a short series there simply contributes
    fewer scored rows. ``error`` is the exception, because it is checked against the panel before
    either engine starts.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    scheme: Literal["expanding", "sliding", "expanding_frozen", "expanding_stale"] = "expanding"
    n_folds: int = Field(default=3, ge=1)
    horizon: int = Field(default=28, gt=0)
    step: int = Field(default=28, gt=0)
    min_train: int = Field(default=180, gt=0)
    decision_metric: DecisionMetric = "wape"

    # What a series too short for the requested fold grid gets. Resolved by
    # `backtest.resolve_geometry`; see the class docstring for what each branch trades away.
    short_series: ShortSeriesPolicy = "adapt"
    # The give-up floor: fewer achievable folds than this and the series is left unscored rather
    # than scored on evidence too thin to rank it. The default of 1 is today's behaviour exactly.
    min_folds: int = Field(default=1, ge=1)
    # The hard training-length minimum `short_series="shrink_train"` may not cross. Required with
    # that mode (and only meaningful there) — without it, shrinking has no stopping rule.
    min_train_floor: int | None = Field(default=None, gt=0)

    # The embargo: observations discarded between train_end and val_start, for a forecast issued
    # with a known reporting lag. `backtest.make_folds` and `engines.bigquery_sql.fold_plan`.
    gap: int = Field(default=0, ge=0)
    # A fixed training width for `sliding`, decoupled from `min_train`'s role as a data floor.
    # Resolved by `backtest.training_width`, which both engines call.
    window: int | None = Field(default=None, gt=0)

    # Also score a blind arm — one fit, never refreshed — alongside the primary one, on the schemes
    # that refit. The frozen schemes run it regardless; this is what lets the *default* scheme
    # answer "what would never refitting have cost me?" without becoming a different measurement.
    # `backtest._walk_folds`.
    control_arm: bool = False

    @model_validator(mode="after")
    def _check(self) -> BacktestConfig:
        if self.min_folds > self.n_folds:
            raise ValueError(
                f"min_folds={self.min_folds} exceeds n_folds={self.n_folds}, so no series could "
                "ever clear the floor and nothing would be scored"
            )
        if self.short_series == "shrink_train" and self.min_train_floor is None:
            raise ValueError(
                "short_series='shrink_train' needs min_train_floor: shrinking the training "
                "requirement without a floor has no stopping rule and would fit on almost nothing"
            )
        if self.short_series != "shrink_train" and self.min_train_floor is not None:
            raise ValueError(
                f"min_train_floor is only read by short_series='shrink_train', not "
                f"'{self.short_series}'; drop it or switch the policy"
            )
        if self.control_arm and self.scheme == "expanding_stale":
            # Refused rather than ignored. Under this scheme the primary arm already *is* the blind
            # arm, so honouring the flag would write a `yhat_stale` column comparing a thing to
            # itself and a `staleness_gap` of zero by construction — a number that reads like a
            # measurement and is an artefact. Silently dropping it would be worse still: the run
            # would look like it had answered the question the flag asks.
            raise ValueError(
                "backtest.control_arm=true with scheme='expanding_stale' has nothing to compare: "
                "that scheme's primary arm is already the blind, never-refreshed model, so the "
                "control arm would be the same model twice. Drop the flag, or set it on "
                "'expanding' or 'sliding' to measure what refitting is buying you there."
            )
        return self


class OutputConfig(BaseModel):
    """What the numbers we ship *mean* — the functional behind ``yhat`` and physical bounds.

    Its own section rather than a field on `BacktestConfig`, even though both of its rules involve
    the backtest, because a reader asking "how do I control the point forecast?" will not look
    under `backtest`, and the docs are a product surface here.

    Every model emits one number per future date, so something decides what that number is. For a
    long time this project decided by accident: most models built their band from
    residual quantiles, the frame assembler took the 0.5 quantile as ``yhat``, and the shipped
    forecast was silently ``prediction + median(in-sample residual)`` — un-named, un-configurable,
    and applied to some models and not others. Measurement said the correction was worth keeping
    (it moved fleet WAPE by 5.7%), so it is the default. This field is what turns it from an
    opinion into a default: the alternative is now sayable.

    ``yhat_raw`` is written alongside ``yhat`` whatever this is set to, so the choice is never
    destructive and the two arms can always be compared after the fact. Physical constraints
    (``floor``, ``cap``, ``floor_col``, ``cap_col``, and ``integer_rounding``) are applied
    post-calibration so ``calibrate_from_oof`` estimates empirical residuals on unclamped raw
    model outputs while ``yhat``, ``yhat_lower``, ``yhat_upper``, ``quantiles``, and scored OOF
    predictions respect physical reality. See `calibration.py`.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    # None means "derive from backtest.decision_metric" — resolved in `RunConfig._normalize`, so
    # the serialized config (and therefore the run_id) always carries the concrete arm rather than
    # a placeholder whose meaning would depend on the code that read it.
    #
    #   raw    — the model's own output, untouched.
    #   median — plus the median residual. Minimises absolute error; the default for the
    #            absolute-error metrics, which is most of them.
    #   mean   — plus the mean residual. Minimises squared error, and drives `bias` to zero by
    #            construction. **Requires a backtest**: the mean shift is estimated from
    #            out-of-fold residuals and there is no in-sample equivalent for a model that
    #            builds its band from quantiles.
    #   auto   — decide per series+model from that cell's own held-out folds, defaulting to the
    #            corrected arm and dropping to `raw` only on evidence. **Requires a backtest** —
    #            there is nothing to decide from otherwise. Unlike the other three this stays
    #            unresolved in the serialized config, because the resolution is per cell; the
    #            run_id records that selection was asked for, and `forecast_metadata` records what
    #            each cell chose. See `calibration.select_arm`.
    point_forecast: Literal["raw", "median", "mean", "auto"] | None = None

    # Physical bounds and discrete rounding (applied post-calibration to yhat, bounds, quantiles,
    # and scored OOF while keeping yhat_raw unclamped for unbiased residual estimation).
    floor: float | None = None
    cap: float | None = None
    floor_col: str | None = None
    cap_col: str | None = None
    integer_rounding: IntegerRounding = "none"

    # Multi-percentile probability fans and Newsvendor / SLA quantile targeting (Phase G.2).
    quantiles: list[float] | None = None
    underage_cost: float | None = Field(default=None, gt=0.0)
    overage_cost: float | None = Field(default=None, gt=0.0)
    target_quantile: float | None = Field(default=None, gt=0.0, lt=1.0)
    calibration_method: CalibrationMethod = "conformal"
    aci_gamma: float = Field(default=0.05, gt=0.0, le=0.5)
    # Opt-in post-run BigQuery Conversational Analytics Agent & Knowledge Catalog sync (Track D.1).
    # Excluded from `run_id` and `model_spec_hash` so toggling operational agent registration never
    # alters run identity.
    ensure_bq_agent: bool = False

    @property
    def effective_target_quantile(self) -> float | None:
        """Resolved operational quantile $q^* = c_u / (c_u + c_o)$ or `target_quantile`."""
        min_q = 1e-6
        max_q = 1.0 - 1e-6
        if self.target_quantile is not None:
            return min(max_q, max(min_q, round(float(self.target_quantile), 6)))
        if self.underage_cost is not None and self.overage_cost is not None:
            ratio = float(self.underage_cost) / float(self.underage_cost + self.overage_cost)
            return min(max_q, max(min_q, round(ratio, 6)))
        return None

    @property
    def effective_quantiles(self) -> tuple[float, ...]:
        """Sorted quantile levels to calibrate and emit for each horizon step."""
        q_star = self.effective_target_quantile
        if self.quantiles is None and q_star is None:
            return (0.1, 0.5, 0.9)
        base = {round(float(q), 6) for q in self.quantiles} if self.quantiles else {0.1, 0.5, 0.9}
        base.add(0.5)
        if q_star is not None:
            base.add(q_star)
        if len(base) < 3:
            base.update((0.1, 0.9))
        return tuple(sorted(base))

    @model_validator(mode="after")
    def _check_bounds(self) -> OutputConfig:
        if self.floor is not None and _is_non_finite(self.floor):
            raise ValueError(f"output.floor must be a finite float (got {self.floor!r})")
        if self.cap is not None and _is_non_finite(self.cap):
            raise ValueError(f"output.cap must be a finite float (got {self.cap!r})")
        if self.floor is not None and self.cap is not None and self.floor > self.cap:
            raise ValueError(f"output.floor ({self.floor}) cannot exceed output.cap ({self.cap})")
        if self.quantiles is not None:
            if not self.quantiles:
                raise ValueError("output.quantiles cannot be empty when specified")
            for q in self.quantiles:
                if _is_non_finite(q) or q <= 0.0 or q >= 1.0:
                    raise ValueError(
                        f"output.quantiles entries must lie strictly in (0, 1); got {q!r}"
                    )
            object.__setattr__(
                self, "quantiles", sorted({round(float(q), 6) for q in self.quantiles})
            )
        if (self.underage_cost is None) != (self.overage_cost is None):
            raise ValueError(
                "output.underage_cost and output.overage_cost must both be specified together"
            )
        if self.underage_cost is not None and (
            _is_non_finite(self.underage_cost) or _is_non_finite(self.overage_cost)
        ):
            raise ValueError(
                "output.underage_cost and output.overage_cost must be finite positive floats"
            )
        if self.target_quantile is not None and _is_non_finite(self.target_quantile):
            raise ValueError(
                f"output.target_quantile must be a finite float in (0, 1); "
                f"got {self.target_quantile!r}"
            )
        if self.target_quantile is not None and self.underage_cost is not None:
            raise ValueError(
                "cannot set both output.target_quantile and output.underage_cost/overage_cost"
            )
        if _is_non_finite(self.aci_gamma):
            raise ValueError(
                f"output.aci_gamma must be a finite float in (0, 0.5]; got {self.aci_gamma!r}"
            )
        return self


class HpoConfig(BaseModel):
    """Hyperparameter optimization on the aligned backtest (optional).

    Off by default. When ``enabled``, an Optuna study tunes each model's ``search_space`` on the
    backtest folds and the winning params are stamped to ``forecast_metadata.best_params`` (see
    `scale_forecasting.hpo`). HPO therefore requires ``backtest.enabled``.

    ``granularity`` is the DS-facing cost knob:

    * ``fleetwide`` (default) — tune each model **once** on a ``sample_size`` sample of series and
      apply the winner across *all* series. The only granularity affordable at the 100k hero scale:
      the study runs on the driver before fan-out (a handful of series × ``n_trials`` fits), not per
      cell.
    * ``per_series`` — tune inside every cell (``n_trials`` fits *per series*). Accurate for the
      tail of hard series but multiplies fit cost by ``n_trials`` fleet-wide; an explicit opt-in.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    engine: Literal["optuna"] = "optuna"
    n_trials: int = Field(default=20, gt=0)
    granularity: Literal["fleetwide", "per_series"] = "fleetwide"
    # Fleetwide sample: how many series to tune on before applying the winner across the fleet.
    sample_size: int = Field(default=20, gt=0)


class EnsembleConfig(BaseModel):
    """Consensus across base models.

    ``strategies`` is a list so several ensembles can run at once. The singular
    ``strategy`` string is accepted as shorthand for a one-element list.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    # Pydantic v2 deep-copies mutable defaults, so a literal default is safe here.
    strategies: list[Strategy] = ["median"]
    prune_threshold: float = Field(default=0.0, ge=0.0)
    top_k: int | None = Field(default=None, gt=0)
    parsimony_margin: float = Field(default=0.0, ge=0.0)
    variant_policy: VariantPolicy = "all"
    similarity_smoothing: float = Field(default=0.0, ge=0.0, le=1.0)

    @field_validator("similarity_smoothing", mode="before")
    @classmethod
    def _validate_similarity_smoothing(cls, v: Any) -> float:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError("ensemble.similarity_smoothing must be a float in [0.0, 1.0].")
        val = float(v)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"ensemble.similarity_smoothing must be in [0.0, 1.0], got {v!r}.")
        return val

    @model_validator(mode="before")
    @classmethod
    def _accept_singular_strategy(cls, data: Any) -> Any:
        # "strategy": "nnls" is shorthand for "strategies": ["nnls"].
        if isinstance(data, dict) and "strategy" in data:
            data = dict(data)
            singular = data.pop("strategy")
            data.setdefault("strategies", [singular] if isinstance(singular, str) else singular)
        return data


class HierarchyConfig(BaseModel):
    """Hierarchical and grouped time-series aggregation and coherent forecast reconciliation.

    Off by default (``enabled: false``). When enabled, ``levels`` defines the cross-sectional
    aggregation hierarchy from top to bottom (for example ``[["region"], ["region", "category"]]``),
    with the total aggregate (``"__total__"``) prepended automatically and the bottom-level series
    (``data.ts_id_col``) at the leaves.

    Implements the Hyndman & Athanasopoulos (FPP3 Ch. 11) and Athanasopoulos et al. (2017, THieF)
    reconciliation projections ``y_tilde = S @ G @ y_hat`` across cross-sectional, temporal, and
    cross-temporal hierarchies:

    * ``bottom_up`` — sum bottom-level forecasts upward via the summing matrix ``S``.
    * ``top_down`` — disaggregate the top-level forecast downward by average historical proportions
      (FPP3 §11.2).
    * ``middle_out`` — anchor on ``middle_level`` (sum upward above it, disaggregate downward below
      it by historical proportions within each middle-level node).
    * ``ols`` — ordinary least squares MinT reconciliation (``W_h = I``).
    * ``wls_struct`` — structural scaling WLS (``W_h = diag(S @ 1)``), requiring only the hierarchy
      structure ``S``.
    * ``wls_var`` — variance scaling WLS (``W_h = diag(W_hat_1)``) weighted by inverse residual
      variances.
    * ``mint_shrink`` — Wickramasuriya et al. (2019) Minimum Trace with Schäfer-Strimmer shrinkage
      covariance of residuals, positive-definite even when ``n_series >> T_obs``.
    * ``mint_nonneg`` — active-set non-negative Minimum Trace reconciliation guaranteeing
      bottom-level forecasts ``>= 0`` while preserving exact additive coherence across all levels.
    * ``cross_temporal_mint`` — simultaneous cross-sectional and temporal Minimum Trace
      reconciliation guaranteeing exact coherence across both hierarchy nodes and temporal buckets.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = False
    levels: list[list[str]] = Field(default_factory=list)
    reconciliation_methods: list[ReconciliationMethod] = [
        "bottom_up",
        "wls_struct",
        "mint_shrink",
    ]
    middle_level: list[str] | None = None
    reconcile_temporal: bool = False
    temporal_aggregations: list[int] | None = None
    cross_temporal: bool = False
    spatial_temporal_weight: float | Literal["auto"] = "auto"
    similarity_hierarchy: bool = False
    similarity_n_clusters: int | Literal["auto"] = "auto"
    similarity_method: SimilarityMethod = "hybrid"

    @property
    def effective_levels(self) -> list[list[str]]:
        """Effective cross-sectional aggregation levels, appending ``["similarity_cluster_id"]``
        when ``similarity_hierarchy=True``."""
        out = [list(lvl) for lvl in self.levels]
        if self.similarity_hierarchy and ["similarity_cluster_id"] not in out:
            out.append(["similarity_cluster_id"])
        return out

    @field_validator("similarity_n_clusters", mode="before")
    @classmethod
    def _validate_similarity_n_clusters(cls, v: Any) -> int | Literal["auto"]:
        if v == "auto":
            return "auto"
        if isinstance(v, bool) or not isinstance(v, int) or v < 2:
            raise ValueError("hierarchy.similarity_n_clusters must be 'auto' or an integer >= 2.")
        return int(v)

    @field_validator("spatial_temporal_weight", mode="before")
    @classmethod
    def _validate_spatial_temporal_weight(cls, v: Any) -> float | Literal["auto"]:
        if v == "auto":
            return "auto"
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(
                "hierarchy.spatial_temporal_weight must be 'auto' or a float in [0.0, 1.0]."
            )
        w = float(v)
        if not math.isfinite(w) or w < 0.0 or w > 1.0:
            raise ValueError(f"hierarchy.spatial_temporal_weight must be in [0.0, 1.0], got {v!r}.")
        return w

    @model_validator(mode="after")
    def _check_hierarchy(self) -> HierarchyConfig:
        if len(set(self.reconciliation_methods)) != len(self.reconciliation_methods):
            raise ValueError(
                f"hierarchy.reconciliation_methods contains duplicates: "
                f"{self.reconciliation_methods}"
            )
        for idx, level in enumerate(self.levels):
            if not level:
                raise ValueError(f"hierarchy.levels[{idx}] is empty; each level must name columns")
            if len(set(level)) != len(level):
                raise ValueError(f"hierarchy.levels[{idx}] repeats a column: {level}")
        if self.similarity_hierarchy:
            object.__setattr__(self, "enabled", True)
        has_spatial_levels = bool(self.levels) or self.similarity_hierarchy
        if (
            self.middle_level is not None
            and has_spatial_levels
            and self.middle_level not in self.effective_levels
        ):
            raise ValueError(
                f"hierarchy.middle_level {self.middle_level} must be one of hierarchy.levels "
                f"{self.effective_levels}"
            )
        if self.temporal_aggregations is not None:
            if not self.temporal_aggregations:
                raise ValueError("hierarchy.temporal_aggregations cannot be empty when provided")
            if len(set(self.temporal_aggregations)) != len(self.temporal_aggregations):
                raise ValueError(
                    "hierarchy.temporal_aggregations contains duplicates: "
                    f"{self.temporal_aggregations}"
                )
            if any(int(m) < 1 for m in self.temporal_aggregations) or all(
                int(m) <= 1 for m in self.temporal_aggregations
            ):
                raise ValueError(
                    "hierarchy.temporal_aggregations must contain positive integer factors > 1; "
                    f"got {self.temporal_aggregations}"
                )
        if self.cross_temporal and not has_spatial_levels:
            raise ValueError(
                "hierarchy.cross_temporal=true requires at least one aggregation level in "
                "hierarchy.levels."
            )
        if self.cross_temporal or (
            "cross_temporal_mint" in self.reconciliation_methods and has_spatial_levels
        ):
            object.__setattr__(self, "reconcile_temporal", True)
            if has_spatial_levels:
                object.__setattr__(self, "enabled", True)
                object.__setattr__(self, "cross_temporal", True)
            if "cross_temporal_mint" not in self.reconciliation_methods:
                object.__setattr__(
                    self,
                    "reconciliation_methods",
                    [*self.reconciliation_methods, "cross_temporal_mint"],
                )
        if self.enabled:
            if not has_spatial_levels and not self.reconcile_temporal and not self.cross_temporal:
                raise ValueError(
                    "hierarchy.enabled=true requires at least one aggregation level in "
                    "hierarchy.levels (e.g. [['region'], ['region', 'category']])"
                )
            if self.cross_temporal and not has_spatial_levels:
                raise ValueError(
                    "hierarchy.cross_temporal=true requires at least one aggregation level in "
                    "hierarchy.levels"
                )
            if not self.reconciliation_methods:
                raise ValueError(
                    "hierarchy.enabled=true requires at least one method in "
                    "hierarchy.reconciliation_methods"
                )
        return self
