"""Pass 1 model portfolio, baseline anchor, lag, and feature compilation policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..monotonicity import infer_monotonic_constraints
from .constants import SCALE_REGIMES
from .panel_profiler import PanelAutoProfile
from .thresholds import evolved_policy_thresholds


def select_default_baselines(
    profile: PanelAutoProfile,
    *,
    where: str = "auto",
    available_models: Sequence[str] | None = None,
    candidate_models: Sequence[str] | None = None,
    selected_models: Sequence[str] | None = None,
    user_baselines: str | Sequence[str] | None = "auto",
) -> list[dict[str, str]]:
    """Build the 4-Anchor Opinionated Baseline Ladder (`baselines='auto'`) or resolve explicit
    user-pinned baselines.

    Returns a list of baseline descriptor dicts with keys `model_type` (alias `model`),
    `baseline_role` (alias `role`), and `description`:
    1. `naive_anchor`: `naive_seasonal` (plus `naive_mean` on intermittent panels)
    2. `plain_univariate_stat`: `theta` / `arima_plus@univariate` / `croston@classic`
    3. `zero_shot_foundation`: `chronos_bolt` / `timesfm_torch@univariate` / `chronos2@univariate`
       / `timesfm@univariate` (when available in the execution environment)
    4. `same_model_univariate`: `<lead_model>@univariate` when exogenous covariates are present
    """

    def _entry(model_type: str, role: str, description: str) -> dict[str, str]:
        return {
            "model_type": model_type,
            "baseline_role": role,
            "model": model_type,
            "role": role,
            "description": description,
        }

    if user_baselines is not None and user_baselines != "auto":
        raw_list = [user_baselines] if isinstance(user_baselines, str) else list(user_baselines)
        entries: list[dict[str, str]] = [
            _entry(
                str(b),
                "user_pinned_baseline",
                f"User-selected baseline anchor ({b}).",
            )
            for b in dict.fromkeys(str(x) for x in raw_list if str(x))
        ]
        if not any(e["model_type"] == "naive_seasonal" for e in entries):
            entries.insert(
                0,
                _entry(
                    "naive_seasonal",
                    "naive_anchor",
                    "Zero-skill seasonal anchor (repeats last seasonal cycle).",
                ),
            )
        return entries

    avail = set(available_models or ())
    cands = list(selected_models if selected_models is not None else (candidate_models or ()))
    has_covs = bool(profile.future_covariates or profile.past_covariates)
    is_intermittent = profile.zero_fraction >= 0.20 or profile.dominant_regime in (
        "intermittent",
        "lumpy",
    )

    ladder: list[dict[str, str]] = [
        _entry(
            "naive_seasonal",
            "naive_anchor",
            "Zero-skill seasonal anchor (repeats last seasonal cycle).",
        )
    ]
    if is_intermittent and ("naive_mean" in avail or "naive_mean" in cands):
        ladder.append(
            _entry(
                "naive_mean",
                "naive_anchor",
                "Unbiased historical mean anchor for intermittent series.",
            )
        )

    # Slot 2: Plain Univariate Statistical Anchor
    if where == "bigquery":
        stat_m = "arima_plus@univariate" if has_covs else "arima_plus"
        ladder.append(
            _entry(
                stat_m,
                "plain_univariate_stat",
                "Plain univariate BigQuery ML ARIMA_PLUS using only target history y.",
            )
        )
    elif is_intermittent and ("croston" in avail or any(m.startswith("croston") for m in cands)):
        ladder.append(
            _entry(
                "croston@classic",
                "plain_univariate_stat",
                "Plain univariate Classic Croston intermittent baseline.",
            )
        )
    else:
        stat_m = "theta"
        ladder.append(
            _entry(
                stat_m,
                "plain_univariate_stat",
                "Plain univariate Theta exponential smoothing baseline using only y.",
            )
        )

    # Slot 3: Zero-Shot Foundation Model Baseline
    if where == "bigquery" and ("timesfm" in avail or any(m.startswith("timesfm") for m in cands)):
        fm_bq = "timesfm@univariate" if has_covs else "timesfm"
        ladder.append(
            _entry(
                fm_bq,
                "zero_shot_foundation",
                "Zero-shot univariate BigQuery AI.FORECAST (TimesFM) foundation baseline.",
            )
        )
    else:
        for fm_cand, fm_uni in (
            ("chronos_bolt", "chronos_bolt"),
            ("timesfm_torch", "timesfm_torch@univariate" if has_covs else "timesfm_torch"),
            ("chronos2", "chronos2@univariate" if has_covs else "chronos2"),
        ):
            if fm_cand in avail or any(m.split("@", 1)[0] == fm_cand for m in cands):
                ladder.append(
                    _entry(
                        fm_uni,
                        "zero_shot_foundation",
                        f"Zero-shot pretrained foundation baseline ({fm_uni}).",
                    )
                )
                break

    # Slot 4: Same-Model Plain Univariate Twin when covariates exist
    if has_covs:
        for cov_base in (
            "lightgbm",
            "regression_lags",
            "xgboost",
            "chronos2",
            "timesfm_torch",
            "arima_plus",
            "timesfm",
        ):
            if any(m.split("@", 1)[0] == cov_base for m in cands) or cov_base in avail:
                uni_twin = f"{cov_base}@univariate"
                if not any(b["model_type"] == uni_twin for b in ladder):
                    ladder.append(
                        _entry(
                            uni_twin,
                            "same_model_univariate",
                            (
                                f"Plain univariate twin of {cov_base} (strips all covariates to "
                                "measure exact exogenous covariate lift)."
                            ),
                        )
                    )
                    break

    return ladder


def _frequency_matched_lags(
    profile: PanelAutoProfile,
    *,
    n_folds: int = 2,
) -> list[int] | None:
    r"""Return frequency-matched target lag depths for non-daily (or short) panels, or ``None``.

    Default `_lag_forecaster.LAGS = (1, 2, 3, 7, 14, 28)` is calibrated for daily series ($m=7$).
    On non-intermittent panels:
    - Hourly (`h`/`H`): `[1, 2, 3, 6, 12, 24, 48, 168]` on long panels ($\ge 300$ obs with $\le 2$
      covariates) to capture diurnal and weekly harmonics.
    - Monthly (`MS`/`ME`/`M`) with $\le 48$ training observations: `[1, 2, 3, 6, 12, 24]` captures
      semi-annual, annual, and 2-year harmonics without discarding 28 months of initial history.
    - Weekly (`W`) with $\le 40$ training observations: `[1, 2, 4, 8, 13]`.
    - Quarterly (`QS`/`QE`/`Q`): `[1, 2, 4, 8]` captures 1-year and 2-year quarterly cycles.
    """
    if profile.zero_fraction >= 0.20 or profile.dominant_regime in ("intermittent", "lumpy"):
        return None

    f_norm = str(profile.freq).strip().upper()
    min_train_obs = max(8, profile.min_n_obs - max(1, n_folds) * profile.horizon)
    max_lag = max(3, min_train_obs - profile.horizon - 8)

    if f_norm in ("H", "1H", "BH"):
        cand = [1, 2, 3, 6, 12, 24, 48, 168] if profile.min_n_obs >= 336 else [1, 2, 3, 6, 12, 24]
    elif f_norm.startswith("M"):
        cand = [1, 2, 3, 6, 12] if profile.min_n_obs <= 64 else [1, 2, 3, 6, 12, 24]
    elif f_norm.startswith("W"):
        cand = [1, 2, 4, 8, 13] if min_train_obs <= 60 else [1, 2, 4, 8, 13, 26, 52]
    elif f_norm.startswith("Q"):
        cand = [1, 2, 4, 8]
    else:
        if min_train_obs <= 35:
            cand = [1, 2, 3, 7, 14]
        else:
            return None

    filtered = [lag for lag in cand if lag <= max_lag]
    return filtered if filtered else [1, 2, 3]


frequency_matched_lags = _frequency_matched_lags


def select_tier_models_and_features(
    profile: PanelAutoProfile,
    *,
    tier: str = "wide_field",
    where: str = "auto",
    goal: str = "accuracy",
    allowed_families: Sequence[str] | None = None,
    available_models: Sequence[str] | None = None,
    threshold_overrides: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile initial Pass 1 model, feature, backtest, and ensemble choices from `profile`.

    Calibrated via Mode A AlphaEvolve (`gemini-3.8-flash` + `gemini-4-argon`) over the canonical
    DGP benchmarks to maximize Forecast Value Added (FVA), covariate signal recovery, interval
    calibration, and wall-clock efficiency across all 5 `n_series` scale regimes.
    """
    avail = set(
        available_models
        if available_models is not None
        else (
            "naive_seasonal",
            "naive_mean",
            "naive_drift",
            "naive_moving_average",
            "theta",
            "holtwinters",
            "stl_bagging",
            "croston",
            "fft",
            "regression_lags",
            "sarimax",
            "autoets",
            "lightgbm",
            "xgboost",
            "catboost",
            "random_forest",
            "chronos_bolt",
            "chronos2",
            "timesfm_torch",
            "tide",
            "tsmixer",
            "patchtst",
            "tft",
            "vertex_tide",
            "vertex_tft",
            "vertex_l2l",
            "vertex_seq2seq",
            "arima_plus",
            "timesfm",
        )
    )
    allowed_fams = (
        set(allowed_families)
        if allowed_families is not None
        else {"statistical", "ml", "deep_learning", "automl", "native"}
    )

    rationales: list[dict[str, str]] = []
    models: list[str] = []
    th = {
        **evolved_policy_thresholds(),
        **(dict(threshold_overrides) if threshold_overrides else {}),
    }
    scale_regime = profile.scale_regime
    regime_meta = SCALE_REGIMES[scale_regime]
    rationales.append(
        {
            "category": "scale_regime",
            "parameter": "scale_regime",
            "value": f"{scale_regime} ({regime_meta['title']})",
            "evidence": f"n_series={profile.n_series}, n_rows={profile.n_rows}",
            "rationale": str(regime_meta["strategy"]),
        }
    )

    def _add_model(m: str, family: str, reason: str, evidence: str) -> None:
        base = m.split("@", 1)[0]
        if family in allowed_fams and base in avail and m not in models:
            models.append(m)
            rationales.append(
                {
                    "category": "models",
                    "parameter": m,
                    "value": f"include ({family})",
                    "evidence": evidence,
                    "rationale": reason,
                }
            )

    # 1. Always anchor with a fast seasonal benchmark for FVA & Diebold-Mariano testing
    _add_model(
        "naive_seasonal",
        "statistical",
        "Establishes the zero-skill seasonal benchmark for Forecast Value Added and DM tests.",
        f"freq={profile.freq}, median_acf={profile.median_acf_season:.2f}",
    )

    is_intermittent_heavy = (
        profile.dominant_regime in ("intermittent", "lumpy")
        or profile.zero_fraction >= 0.20
        or profile.median_adi >= 1.32
        or (
            profile.regime_shares.get("intermittent", 0.0) + profile.regime_shares.get("lumpy", 0.0)
        )
        >= float(th.get("intermittent_share_min", 0.25))
    )
    has_cold_start = (
        profile.dominant_regime == "cold_start"
        or profile.regime_shares.get("cold_start", 0.0) > 0.05
        or profile.min_n_obs < max(28, 2 * profile.horizon)
    )
    has_covs = bool(profile.future_covariates or profile.past_covariates)
    skip_slow_local_stat = (
        where == "local" and scale_regime in ("medium", "large", "hyperscale")
    ) or (scale_regime in ("large", "hyperscale"))
    allow_local_foundation = where != "local" or profile.n_series <= 200

    # 2. Tier-progressive & scale-aware model selection
    if where == "bigquery":
        _add_model(
            "arima_plus",
            "native",
            "In-warehouse BigQuery ML ARIMA_PLUS with automatic seasonality and holiday detection.",
            f"where='bigquery', fut_covs={len(profile.future_covariates)}",
        )
        if has_covs and tier != "first_light":
            _add_model(
                "arima_plus@univariate",
                "native",
                "Plain univariate ARIMA_PLUS twin to measure exact exogenous covariate lift.",
                f"fut_covs={len(profile.future_covariates)}",
            )
        if tier != "first_light":
            _add_model(
                "timesfm",
                "native",
                "In-warehouse BigQuery AI.FORECAST (TimesFM zero-shot foundation model).",
                f"tier='{tier}', where='bigquery'",
            )
            if has_covs and tier in ("deep_sky", "deep_field"):
                _add_model(
                    "timesfm@univariate",
                    "native",
                    "Zero-shot univariate TimesFM baseline to isolate multivariate lift.",
                    f"tier='{tier}', fut_covs={len(profile.future_covariates)}",
                )
    elif tier == "first_light":
        _add_model(
            "theta",
            "statistical",
            "Fast M3-winning exponential smoothing with drift (~0.14s/cell).",
            f"dominant_regime={profile.dominant_regime}",
        )
        if is_intermittent_heavy:
            _add_model(
                "croston@tsb",
                "statistical",
                "Teunter-Syntetos-Babai intermittent demand estimator handles zero-heavy series.",
                f"zero_fraction={profile.zero_fraction:.2%}, ADI={profile.median_adi:.2f}",
            )
        _add_model(
            "lightgbm",
            "ml",
            "Fast gradient boosted decision trees capturing lags and covariates.",
            f"n_series={profile.n_series}, covariates={len(profile.future_covariates)}",
        )
        if bool(th.get("first_light_include_regression_lags", False)) and (
            profile.future_covariates or abs(profile.end_to_start_ratio - 1.0) >= 0.25
        ):
            _add_model(
                "regression_lags",
                "ml",
                "Fast ridge lag regression for linear trend and exogenous elasticity.",
                f"fut_covs={len(profile.future_covariates)}, "
                f"growth={profile.end_to_start_ratio:.2f}",
            )
    elif tier == "wide_field":
        _add_model(
            "theta",
            "statistical",
            "Robust trend + seasonal statistical baseline.",
            f"median_n_obs={profile.median_n_obs}",
        )
        if scale_regime != "hyperscale":
            _add_model(
                "holtwinters",
                "statistical",
                "Captures damped trend and seasonal harmonics cleanly.",
                f"median_acf={profile.median_acf_season:.2f}",
            )
        _add_model(
            "fft",
            "statistical",
            "Fast Fourier harmonic extrapolation for periodic seasonal cycles.",
            f"dominant_regime={profile.dominant_regime}",
        )
        if is_intermittent_heavy:
            _add_model(
                "naive_mean",
                "statistical",
                "Unbiased level anchor for high-sparsity intermittent demand.",
                f"zero_fraction={profile.zero_fraction:.2%}",
            )
            _add_model(
                "croston@classic",
                "statistical",
                "Classic Croston separate size/interval exponential smoothing.",
                f"ADI={profile.median_adi:.2f}",
            )
            _add_model(
                "croston@sba",
                "statistical",
                "Syntetos-Boylan bias-corrected intermittent demand estimator.",
                f"ADI={profile.median_adi:.2f}, CV2={profile.median_cv2:.2f}",
            )
            _add_model(
                "croston@tsb",
                "statistical",
                "TSB probability-updating intermittent estimator for obsolescence/lumpy SKUs.",
                f"zero_fraction={profile.zero_fraction:.2%}",
            )
        _add_model(
            "lightgbm",
            "ml",
            "GBDT learner capturing nonlinear lag and exogenous patterns.",
            f"n_series={profile.n_series}, fut_covs={len(profile.future_covariates)}",
        )
        _add_model(
            "xgboost",
            "ml",
            "Complementary regularized gradient boosted trees for diverse ensemble blending.",
            f"n_series={profile.n_series}",
        )
        _add_model(
            "regression_lags",
            "ml",
            "Fast ridge lag regression providing linear extrapolation and attribution weights.",
            f"end_to_start_ratio={profile.end_to_start_ratio:.2f}",
        )
        if "chronos_bolt" in avail and allow_local_foundation:
            cb_spec = "chronos_bolt@global" if profile.n_series >= 15 else "chronos_bolt"
            _add_model(
                cb_spec,
                "deep_learning",
                "Zero-shot pretrained foundation baseline excels on cold-start and complex series.",
                f"has_cold_start={has_cold_start}, scale_regime={scale_regime}",
            )
    elif tier in ("deep_sky", "deep_field"):
        fast_stats = (
            ("theta", "Fast statistical baseline for trend + seasonality."),
            ("holtwinters", "Triple exponential smoothing for seasonal series."),
            ("fft", "Fast Fourier harmonic decomposition."),
        )
        for stat_m, desc in fast_stats:
            if scale_regime == "hyperscale" and stat_m == "holtwinters":
                continue
            _add_model(stat_m, "statistical", desc, f"tier={tier}")

        if not skip_slow_local_stat:
            for slow_m, desc in (
                ("autoets", "State-space Error-Trend-Seasonal automatic selection."),
                ("stl_bagging", "Bagged STL decomposition for variance reduction."),
            ):
                _add_model(slow_m, "statistical", desc, f"tier={tier}, scale_regime={scale_regime}")
        else:
            rationales.append(
                {
                    "category": "scale_guardrail",
                    "parameter": "autoets, stl_bagging",
                    "value": "pruned_for_scale",
                    "evidence": f"n_series={profile.n_series}, scale_regime='{scale_regime}'",
                    "rationale": (
                        "Skipped slow O(T^2) per-series state-space fits at medium/large scale in "
                        "favor of vectorized statistical and @global pooled learners."
                    ),
                }
            )
        if is_intermittent_heavy:
            _add_model("naive_mean", "statistical", "Level anchor for sparse demand.", "sparse")
            _add_model("croston@classic", "statistical", "Classic Croston estimator.", "sparse")
            _add_model("croston@sba", "statistical", "SBA intermittent estimator.", "sparse")
            _add_model("croston@tsb", "statistical", "TSB intermittent estimator.", "sparse")
        for ml_m, desc in (
            ("lightgbm", "Gradient boosted trees across lags and covariates."),
            ("xgboost", "Regularized gradient boosted trees across lags and covariates."),
            ("catboost", "Symmetric oblivious trees resistant to covariate overfitting."),
            ("regression_lags", "Penalized ridge lag model for clean elasticity."),
        ):
            _add_model(ml_m, "ml", desc, f"tier={tier}")
        for dl_m, desc in (
            ("tide", "Time-series Dense Encoder (TiDE) for global nonlinear covariate projection."),
            ("tsmixer", "All-MLP time- and feature-mixing neural architecture."),
            ("chronos_bolt", "Zero-shot univariate foundation model baseline."),
        ):
            if dl_m in avail and (allow_local_foundation or dl_m in ("tide", "tsmixer")):
                # On micro panels (<15 series) with low cross-series correlation, avoid overfitting
                # trained global neural nets on tiny sample sizes unless tier == deep_field
                if (
                    dl_m in ("tide", "tsmixer")
                    and scale_regime == "micro"
                    and tier != "deep_field"
                    and profile.cross_series_corr < 0.45
                    and where == "local"
                ):
                    continue
                spec_dl = f"{dl_m}@global" if profile.n_series >= 4 else dl_m
                _add_model(spec_dl, "deep_learning", desc, f"tier={tier}")
        if tier == "deep_field":
            for extra_dl in ("patchtst", "tft", "chronos2", "timesfm_torch"):
                if extra_dl in avail and allow_local_foundation:
                    spec_ex = f"{extra_dl}@global" if profile.n_series >= 4 else extra_dl
                    _add_model(
                        spec_ex,
                        "deep_learning",
                        f"Deep Field neural/foundation specialist ({extra_dl}).",
                        "tier=deep_field",
                    )
                    if has_covs and extra_dl in ("chronos2", "timesfm_torch"):
                        uni_fm = f"{extra_dl}@univariate"
                        _add_model(
                            uni_fm,
                            "deep_learning",
                            f"Zero-shot univariate foundation baseline for {extra_dl}.",
                            f"fut_covs={len(profile.future_covariates)}",
                        )
            if "automl" in allowed_fams and (
                (allowed_families is not None and "automl" in allowed_families)
                or (where == "cloud_all" and profile.n_series >= 100)
            ):
                _add_model(
                    "vertex_tide",
                    "automl",
                    "Managed Vertex AI AutoML TiDE trainer for large fleet deep_field runs.",
                    f"n_series={profile.n_series}, where={where}",
                )
            if where in ("auto", "bigquery", "cloud_all") and not profile.source_table.startswith(
                "dataframe"
            ):
                _add_model(
                    "arima_plus",
                    "native",
                    "In-warehouse BigQuery ML ARIMA_PLUS running in parallel with Python families.",
                    "where=cloud",
                )

    if not models:
        models = ["naive_seasonal", "theta"]

    # 2.5. Data Grid Hygiene: Pre-Launch Leading Zeros & Timestamp Gaps
    trim_leading_zeros = bool(profile.leading_zero_share >= 0.10)
    if trim_leading_zeros:
        rationales.append(
            {
                "category": "data",
                "parameter": "data.trim_leading_zeros",
                "value": "True",
                "evidence": f"leading_zero_share={profile.leading_zero_share:.1%}",
                "rationale": (
                    "Trims pre-launch leading zero runs before each series' first active sale so "
                    "pre-launch zeros do not distort trend or intermittency estimates."
                ),
            }
        )

    grid_policy = (
        ("fill_zero" if (is_intermittent_heavy or profile.integer_valued) else "linear")
        if profile.missing_date_gap_share > 0.0
        else "strict"
    )
    if grid_policy != "strict":
        rationales.append(
            {
                "category": "data",
                "parameter": "data.grid_policy",
                "value": grid_policy,
                "evidence": f"missing_date_gap_share={profile.missing_date_gap_share:.1%}",
                "rationale": (
                    f"Internal timestamp gaps detected across {profile.missing_date_gap_share:.1%} "
                    f"of series; setting grid_policy='{grid_policy}' to regularize the date index."
                ),
            }
        )

    # 3. Target Transformation (Box-Cox / Log1p / Compositional Simplex)
    simplex_sum: float | None = None
    if profile.is_compositional_simplex:
        simplex_sum = round(float(profile.simplex_total or 1.0), 4)
        rationales.append(
            {
                "category": "features",
                "parameter": "features.simplex_sum",
                "value": str(simplex_sum),
                "evidence": (
                    f"is_compositional_simplex=True, simplex_total={simplex_sum}, "
                    f"n_series={profile.n_series}"
                ),
                "rationale": (
                    "Series form a constant-sum compositional simplex across timestamps; "
                    "enforces exact simplex closure and Aitchison log-ratio variants."
                ),
            }
        )
        if where != "bigquery":
            _add_model(
                "theta@transform_ilr",
                "statistical",
                "Isometric log-ratio (ILR) compositional simplex transform on Theta.",
                f"simplex_total={simplex_sum}",
            )
            if tier != "first_light":
                _add_model(
                    "regression_lags@transform_clr",
                    "ml",
                    "Centered log-ratio (CLR) compositional simplex transform on ridge lags.",
                    f"simplex_total={simplex_sum}",
                )

    use_log1p = (
        not profile.is_compositional_simplex
        and tier != "first_light"
        and profile.non_negative
        and not profile.integer_valued
        and profile.level_vol_corr >= float(th.get("log1p_level_vol_corr_min", 0.68))
        and profile.end_to_start_ratio >= float(th.get("log1p_growth_ratio_min", 1.55))
    )
    target_transform = "log1p" if use_log1p else "none"
    if use_log1p:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.target_transform",
                "value": "log1p",
                "evidence": (
                    f"level_vol_corr={profile.level_vol_corr:.2f}, "
                    f"growth_ratio={profile.end_to_start_ratio:.2f}"
                ),
                "rationale": (
                    "Variance scales multiplicatively with series level; log1p stabilizes "
                    "variance and prevents downward linear extrapolation bias."
                ),
            }
        )

    # 4. Structural Breaks, Outlier Scrubbing & Calendar/Fourier Harmonics
    level_shift = tier != "first_light" and profile.structural_break_share >= float(
        th.get("structural_break_share_min", 0.20)
    )
    if level_shift:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.level_shift",
                "value": "True",
                "evidence": f"structural_break_share={profile.structural_break_share:.1%}",
                "rationale": (
                    "Binary-segmentation detected step-change level shifts in >=20% of series; "
                    "adding step indicators prevents historical pre-break levels from biasing fits."
                ),
            }
        )

    outlier_policy = (
        "stl_resid"
        if (
            tier != "first_light"
            and profile.outlier_spike_share >= float(th.get("outlier_spike_share_min", 0.15))
        )
        else "none"
    )
    if outlier_policy != "none":
        rationales.append(
            {
                "category": "features",
                "parameter": "features.outlier_policy",
                "value": outlier_policy,
                "evidence": f"outlier_spike_share={profile.outlier_spike_share:.1%}",
                "rationale": (
                    "Isolated >4.5-MAD historical spikes detected; STL-residual scrubbing "
                    "prevents extreme one-off anomalies from distorting trend and lag weights."
                ),
            }
        )

    trading_days = bool(
        profile.freq in ("MS", "ME", "M", "QS", "QE", "Q") and profile.median_n_obs >= 24
    )
    if trading_days:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.trading_days",
                "value": "True",
                "evidence": f"freq='{profile.freq}', median_n_obs={profile.median_n_obs}",
                "rationale": (
                    "Monthly/quarterly aggregation benefits from X-13 weekday-vs-weekend trading "
                    "day counts per calendar period."
                ),
            }
        )

    f_norm = str(profile.freq).strip().upper()
    fourier = bool(
        (
            tier in ("deep_sky", "deep_field")
            and profile.median_acf_season >= 0.40
            and profile.median_n_obs >= 2 * max(7, profile.horizon)
        )
        or (tier != "first_light" and f_norm in ("H", "1H", "BH") and profile.median_n_obs >= 336)
    )
    if fourier:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.fourier",
                "value": "True",
                "evidence": (
                    f"freq='{profile.freq}', median_acf_season={profile.median_acf_season:.2f}, "
                    f"tier='{tier}'"
                ),
                "rationale": (
                    "Strong periodic autocorrelation or sub-daily multi-seasonality warrants "
                    "harmonic sine/cosine Fourier terms for tree and linear lag learners."
                ),
            }
        )

    # 5. Stockout Censoring Imputation
    censored_col = profile.censored_col
    if censored_col:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.censored_col",
                "value": censored_col,
                "evidence": f"censored_col='{censored_col}' present in panel",
                "rationale": (
                    "Enables fold-safe censored demand imputation so historical stockout dates "
                    "are reconstructed to latent demand before fitting."
                ),
            }
        )

    # 6. SBC Demand Regime Routing & Short-Series Handling
    regime_routing = is_intermittent_heavy or (
        len([s for s in profile.regime_shares.values() if s >= 0.15]) >= 2
        and (is_intermittent_heavy or has_cold_start)
    )
    if regime_routing:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.regime_routing",
                "value": "True",
                "evidence": f"regimes={profile.regime_shares}",
                "rationale": (
                    "Panel mixes heterogeneous Syntetos-Boylan-Croston demand regimes; routing "
                    "prevents smooth tree/ARIMA models from overfitting sparse/cold-start SKUs."
                ),
            }
        )
    if has_cold_start:
        rationales.append(
            {
                "category": "cold_start_transfer",
                "parameter": "cold_start_donor_transfer",
                "value": f"donor_similarity={profile.cold_start_donor_similarity:.2f}",
                "evidence": (
                    f"cold_start_share={profile.regime_shares.get('cold_start', 0.0):.1%}, "
                    f"min_n_obs={profile.min_n_obs}"
                ),
                "rationale": (
                    "Short-history cold-start series detected; analog donor prior transfer and "
                    "SBC regime routing blend mature donor seasonal profiles with empirical-Bayes "
                    "shrinkage."
                ),
            }
        )

    # 7. Physical Output Constraints & Goal Alignment
    floor: float | None = 0.0 if profile.non_negative else None
    if floor is not None:
        rationales.append(
            {
                "category": "output",
                "parameter": "output.floor",
                "value": "0.0",
                "evidence": "min(y) >= 0.0 across 100% of historical observations",
                "rationale": "Enforces physical non-negativity on point forecasts and bounds.",
            }
        )

    integer_rounding = (
        "cumulative_round"
        if (profile.integer_valued and is_intermittent_heavy)
        else ("round" if profile.integer_valued else "none")
    )
    if integer_rounding != "none":
        rationales.append(
            {
                "category": "output",
                "parameter": "output.integer_rounding",
                "value": integer_rounding,
                "evidence": f"integer_valued=True, intermittent={is_intermittent_heavy}",
                "rationale": (
                    "Preserves integer count semantics while cumulative_round prevents "
                    "fractional intermittent demand from rounding down to zero every day."
                ),
            }
        )

    underage_cost: float | None = None
    overage_cost: float | None = None
    target_quantile: float | None = None
    if goal == "service_level":
        decision_metric = "pinball"
        quantiles = [0.1, 0.5, 0.9, 0.95]
        underage_cost = 9.0
        overage_cost = 1.0
    elif goal == "probabilistic":
        decision_metric = "interval_score"
        quantiles = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    else:
        decision_metric = "mase" if is_intermittent_heavy else "wape"
        quantiles = [0.1, 0.5, 0.9]

    rationales.append(
        {
            "category": "backtest",
            "parameter": "backtest.decision_metric",
            "value": decision_metric,
            "evidence": f"goal='{goal}', intermittent={is_intermittent_heavy}",
            "rationale": (
                f"Optimizes model selection and ensemble weights for {decision_metric.upper()} "
                f"under goal='{goal}'."
            ),
        }
    )

    # 8. Backtest Folds, Ablations & Ensembling
    max_feasible_folds = max(
        1, min(3, (profile.median_n_obs - profile.horizon - 10) // max(1, profile.horizon))
    )
    if scale_regime == "hyperscale":
        n_folds = 1 if tier in ("first_light", "wide_field") else min(max_feasible_folds, 2)
    else:
        n_folds = (
            1
            if tier == "first_light"
            else min(max_feasible_folds, 2 if tier == "wide_field" else 3)
        )

    include_univariate_baselines = has_covs and tier != "first_light"
    ablation_modes = (
        ["univariate", "local_univariate"]
        if (has_covs and tier in ("deep_sky", "deep_field"))
        else []
    )

    if tier == "first_light":
        _valid_strats = {
            "mean",
            "median",
            "inverse_error",
            "champion",
            "horizon_specialist",
            "nnls",
            "ridge",
            "xgb",
        }
        raw_strats = list(th.get("first_light_ensemble_strategies", ["inverse_error", "mean"]))
        ensemble_strategies = [s for s in raw_strats if s in _valid_strats] or [
            "inverse_error",
            "mean",
        ]
        sel_cand = str(th.get("first_light_selection_rule", "best_single"))
        selection_rule = (
            sel_cand if sel_cand in {"best_single", "best_ensemble", "champion"} else "best_single"
        )
    elif tier == "wide_field":
        ensemble_strategies = (
            ["inverse_error", "nnls", "ridge"] if n_folds >= 2 else ["inverse_error", "mean"]
        )
        selection_rule = "champion"
    else:
        ensemble_strategies = ["inverse_error", "nnls", "ridge"]
        selection_rule = "champion"

    ensemble_top_k: int | None = (
        3
        if scale_regime == "hyperscale"
        else (5 if (len(models) >= 7 or scale_regime == "large") else None)
    )
    parsimony_margin = 0.005

    hpo_enabled = tier in ("deep_sky", "deep_field") and scale_regime != "hyperscale"
    hpo_trials = 6 if tier == "deep_sky" else (12 if tier == "deep_field" else 0)
    hpo_granularity = (
        "per_series" if (scale_regime == "micro" and tier == "deep_field") else "fleetwide"
    )

    n_est_fast = int(th.get("tree_n_estimators_fast", 80))
    model_params: dict[str, dict[str, Any]] = {}
    if profile.median_n_obs <= 365 and tier in ("first_light", "wide_field"):
        for tree_m in ("lightgbm", "xgboost"):
            if any(m.split("@", 1)[0] == tree_m for m in models):
                model_params[tree_m] = {"n_estimators": n_est_fast}

    freq_lags = _frequency_matched_lags(profile, n_folds=n_folds)
    if freq_lags is not None:
        lag_models_present: list[str] = []
        for lag_m in ("lightgbm", "xgboost", "catboost", "random_forest", "regression_lags"):
            if any(m.split("@", 1)[0] == lag_m for m in models):
                model_params.setdefault(lag_m, {})["lags"] = list(freq_lags)
                lag_models_present.append(lag_m)
        if lag_models_present:
            rationales.append(
                {
                    "category": "models",
                    "parameter": "model_params.*.lags",
                    "value": str(freq_lags),
                    "evidence": f"freq='{profile.freq}', min_n_obs={profile.min_n_obs}",
                    "rationale": (
                        f"Configured frequency-matched target lags {freq_lags} across "
                        f"{', '.join(lag_models_present)} to align lag depths with "
                        f"'{profile.freq}' seasonality and available training history."
                    ),
                }
            )

    inferred_mono = dict(profile.monotonic_constraints) or infer_monotonic_constraints(
        [*profile.future_covariates, *profile.past_covariates]
    )
    if inferred_mono:
        rationales.append(
            {
                "category": "features",
                "parameter": "features.monotonic_constraints",
                "value": str(inferred_mono),
                "evidence": f"price/promo drivers detected: {list(inferred_mono.keys())}",
                "rationale": (
                    "Enforces structural sign guardrails (negative price elasticity, "
                    "non-negative promotional lift) on tree and linear lag learners."
                ),
            }
        )

    return {
        "models": models,
        "model_params": model_params,
        "scale_regime": scale_regime,
        "trim_leading_zeros": trim_leading_zeros,
        "grid_policy": grid_policy,
        "target_transform": target_transform,
        "simplex_sum": simplex_sum,
        "outlier_policy": outlier_policy,
        "level_shift": level_shift,
        "trading_days": trading_days,
        "fourier": fourier,
        "censored_col": censored_col,
        "monotonic_constraints": inferred_mono,
        "horizon_strategy": "recursive",
        "regime_routing": regime_routing,
        "include_univariate_baselines": include_univariate_baselines,
        "ablation_modes": ablation_modes,
        "ensemble_strategies": ensemble_strategies,
        "ensemble_top_k": ensemble_top_k,
        "parsimony_margin": parsimony_margin,
        "selection_rule": selection_rule,
        "n_folds": n_folds,
        "hpo_enabled": hpo_enabled,
        "hpo_trials": hpo_trials,
        "hpo_granularity": hpo_granularity,
        "floor": floor,
        "integer_rounding": integer_rounding,
        "underage_cost": underage_cost,
        "overage_cost": overage_cost,
        "target_quantile": target_quantile,
        "quantiles": quantiles,
        "decision_metric": decision_metric,
        "rationales": rationales,
    }
