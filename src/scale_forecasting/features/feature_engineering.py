"""Declarative feature engineering (holidays, Fourier, trading days, lags, future design)."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ConfigError
from ..holiday_window import build_holiday_window_features
from ..seasonality import periods_per_year
from ..transforms import apply_transform
from .target_hygiene import clean_training_target, regularize_series_grid, with_inferred_freq

if TYPE_CHECKING:
    from ..config_schema import RunConfig


def parse_similarity_cluster_col(series: pd.Series) -> pd.Series:
    """Parse ``similarity_cluster_id`` values (``"sim_cluster_3"`` or numeric) to floats."""
    raw = series.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)$", expand=False)
    return pd.to_numeric(raw, errors="coerce").fillna(-1.0).astype(float)


_parse_similarity_cluster_col = parse_similarity_cluster_col


def holiday_frame(
    cfg: RunConfig,
    *,
    dates: pd.DatetimeIndex | Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Canonical holiday calendar for the run.

    ``features.holidays`` lists ISO country codes (e.g. ``["US"]``). Returns a frame with
    ``ds`` (datetime64[ns]) and ``holiday`` (name) columns, empty when none configured.
    Derives the year range dynamically from ``dates`` (with +/- 1 year padding for lead/lag
    windows), falling back to ``range(2015, 2036)`` when no dates are supplied.
    """
    codes = cfg.features.holidays
    if not codes:
        return pd.DataFrame({"ds": pd.to_datetime([]), "holiday": pd.array([], dtype="string")})

    import holidays as holidays_pkg

    years: range = range(2015, 2036)
    if dates is not None:
        parsed_dates = pd.to_datetime(pd.Index(dates), errors="coerce").dropna()
        if len(parsed_dates) > 0:
            min_yr = int(parsed_dates.min().year) - 1
            max_yr = int(parsed_dates.max().year) + 1
            years = range(max(1900, min_yr), min(2200, max_yr) + 1)
    records: list[tuple[pd.Timestamp, str]] = []
    for code in codes:
        try:
            cal = holidays_pkg.country_holidays(code, years=years)
        except NotImplementedError as e:
            raise ConfigError(f"unknown holiday country code '{code}'") from e
        for day, name in cal.items():
            records.append((pd.Timestamp(day), str(name)))

    records.sort(key=lambda r: r[0])
    ds = pd.DatetimeIndex([r[0] for r in records]).as_unit("ns")
    names = pd.array([r[1] for r in records], dtype="string")
    return pd.DataFrame({"ds": ds, "holiday": names})


# --- level shift ---------------------------------------------------------------

# A candidate split must leave at least this many observations on each side, so the
# statistic is never dominated by a two-point "segment" at the edge of the history.
_MIN_SEGMENT = 8
# Accept a changepoint only when the standardized mean gap clears this many sigma. 3.0 is
# the usual "clearly not noise" bar; below it we emit an all-zero column rather than hand a
# model a spurious regressor, which is the failure that matters at fleet scale (a false
# positive on one series in ten thousand is a forecast nobody reviews).
_LEVEL_SHIFT_SIGMA = 3.0


def level_shift_step(y: pd.Series) -> np.ndarray:
    """Detect one abrupt level shift in ``y`` and return it as a 0/1 step dummy.

    The shipped example data contains exactly this pattern — `data_gen.generator` gives every
    archetype a ``level_shift_prob`` and applies a single additive jump partway through the
    history — and it is the common real shape too (a re-baselined product, a store
    reopening, a units→cases change). A model that cannot see it fits the *average* of two
    regimes and is biased for the whole horizon.

    The encoding is a **step**, not a spike: 0 before the changepoint, 1 from it onward, and
    (in `build_future_features`) 1 across the entire horizon, because a level shift persists
    — that is what distinguishes it from an outlier. A regression model then learns the jump
    as one coefficient and carries it forward.

    Detection is a single-changepoint binary segmentation, computed in one vectorized pass
    (O(n) via cumulative sums) because this runs once per series across millions of them: for
    every admissible split, standardize the gap between segment means by a robust noise
    estimate and take the argmax. Returns all zeros when nothing clears `_LEVEL_SHIFT_SIGMA`
    or the series is too short to split — never a spurious constant column.
    """
    values = y.to_numpy(dtype=float)
    n = values.size
    if n < 2 * _MIN_SEGMENT:
        return np.zeros(n)

    # Noise scale from first differences (MAD-based, so a genuine jump — one large diff —
    # cannot inflate the very yardstick used to judge it). sigma_diff = sqrt(2)*sigma_level.
    diffs = np.diff(values)
    mad = float(np.median(np.abs(diffs - np.median(diffs))))
    sigma = mad * 1.4826 / np.sqrt(2.0)
    if not np.isfinite(sigma) or sigma <= 0.0:
        return np.zeros(n)

    # Segment means for every split k (left = [0,k), right = [k,n)) straight off the cumsum.
    total = float(values.sum())
    cumulative = np.cumsum(values)
    k = np.arange(_MIN_SEGMENT, n - _MIN_SEGMENT + 1)
    left_mean = cumulative[k - 1] / k
    right_mean = (total - cumulative[k - 1]) / (n - k)
    # Standard two-sample scaling: a gap seen over more observations is stronger evidence.
    statistic = np.abs(left_mean - right_mean) * np.sqrt(k * (n - k) / n) / sigma

    best = int(np.argmax(statistic))
    if statistic[best] < _LEVEL_SHIFT_SIGMA:
        return np.zeros(n)
    step = np.zeros(n)
    step[k[best] :] = 1.0
    return step


# --- feature frames --------------------------------------------------------------


def extract_static_covariates(series: pd.DataFrame, cfg: RunConfig) -> dict[str, object]:
    """Validate and extract series-constant static covariates for one ``ts_id`` (pure).

    Static covariates (``features.static_covariates``, e.g. ``region``, ``category``, ``archetype``)
    carry series-level metadata for global/hybrid models and hierarchical grouping. Because they are
    constant within a single series (and may be categorical strings), they are deliberately omitted
    from the single-series local design matrix ``X`` — where a constant column is collinear with the
    model intercept — and surfaced here as a clean ``{col: value}`` mapping.
    """
    static_cols = cfg.features.static_covariates
    if not static_cols:
        return {}
    if series.empty:
        raise ConfigError("cannot extract static covariates from an empty series")
    out: dict[str, object] = {}
    for name in static_cols:
        if name not in series.columns:
            raise ConfigError(f"static covariate column '{name}' not found in series")
        col = series[name]
        if col.isna().any():
            raise ConfigError(f"static covariate column '{name}' has missing (null) values")
        if col.nunique(dropna=False) > 1:
            raise ConfigError(
                f"static covariate column '{name}' must be constant within a series; "
                f"got multiple values: {col.unique().tolist()[:5]}"
            )
        val = col.iloc[0]
        out[name] = val.item() if hasattr(val, "item") else val
    return out


def _trading_day_terms(index: pd.DatetimeIndex, freq: str) -> dict[str, np.ndarray]:
    """Deterministic X-13 style trading-day calendar features from ``index`` and ``freq`` (pure).

    Emits ``days_in_period``, ``n_weekdays`` (Mon–Fri count), and ``n_weekend_days`` (Sat–Sun count)
    so monthly/quarterly models capture calendar-length and weekend-composition shifts while daily
    and weekly models see exact weekday/weekend indicators.
    """
    n = len(index)
    if n == 0:
        empty = np.array([], dtype=float)
        return {"days_in_period": empty, "n_weekdays": empty, "n_weekend_days": empty}

    freq_upper = str(freq).upper()
    if freq_upper.startswith(("M", "Q", "Y", "A")):
        days_arr = np.zeros(n, dtype=float)
        wk_arr = np.zeros(n, dtype=float)
        we_arr = np.zeros(n, dtype=float)
        for i, ts in enumerate(index):
            if freq_upper.startswith("M"):
                start = pd.Timestamp(year=ts.year, month=ts.month, day=1)
                end = start + pd.offsets.MonthEnd(1)
            elif freq_upper.startswith("Q"):
                q_month = ((ts.month - 1) // 3) * 3 + 1
                start = pd.Timestamp(year=ts.year, month=q_month, day=1)
                end = start + pd.offsets.QuarterEnd(1)
            else:
                start = pd.Timestamp(year=ts.year, month=1, day=1)
                end = pd.Timestamp(year=ts.year, month=12, day=31)
            span = pd.date_range(start, end, freq="D")
            dow = span.dayofweek.to_numpy()
            days_arr[i] = float(len(span))
            wk_arr[i] = float(np.sum(dow < 5))
            we_arr[i] = float(np.sum(dow >= 5))
        return {"days_in_period": days_arr, "n_weekdays": wk_arr, "n_weekend_days": we_arr}

    if freq_upper.startswith("W"):
        return {
            "days_in_period": np.full(n, 7.0, dtype=float),
            "n_weekdays": np.full(n, 5.0, dtype=float),
            "n_weekend_days": np.full(n, 2.0, dtype=float),
        }

    dow = index.dayofweek.to_numpy()
    is_wk = (dow < 5).astype(float)
    is_we = (dow >= 5).astype(float)
    return {
        "days_in_period": index.days_in_month.to_numpy(dtype=float),
        "n_weekdays": is_wk,
        "n_weekend_days": is_we,
    }


def build_features(
    series: pd.DataFrame,
    cfg: RunConfig,
    lam: float | None = None,
    owns_covariate_lags: bool = False,
) -> tuple[pd.Series, pd.DataFrame | None]:
    """Build ``(y, X)`` fit inputs for one series.

    ``series`` is one ts_id's rows with the configured date/target (and optional covariates)
    columns. ``y`` is returned indexed by ds, sorted, with fold-safe target hygiene
    (`grid_policy`, `trim_leading_zeros`, `censored_col`, `outlier_policy`) and the transform
    applied, and with the index's frequency set whenever the dates are regular (see
    `_with_inferred_freq`). ``X`` carries any configured dynamic covariates (``exog``,
    ``future_covariates``, ``past_covariates``), an ``is_holiday`` flag, Fourier terms,
    ``trading_days`` terms, ``level_shift``, ``is_outlier`` (when ``outlier_policy="flag"``),
    similarity cluster features (when ``similarity_cluster_feature=True``), and lagged covariates
    — aligned to ``y`` — or None when nothing is configured.
    """
    d, f = cfg.data, cfg.features
    exog_lags = {} if owns_covariate_lags else f.exog_lags
    if d.date_col not in series or d.target_col not in series:
        raise ConfigError(
            f"series missing required columns '{d.date_col}'/'{d.target_col}'; "
            f"has {list(series.columns)}"
        )
    if f.static_covariates:
        extract_static_covariates(series, cfg)

    frame = regularize_series_grid(series, cfg).copy()
    frame[d.date_col] = pd.to_datetime(frame[d.date_col]).astype("datetime64[ns]")
    frame = frame.sort_values(d.date_col).set_index(d.date_col)
    frame.index.name = "ds"
    frame.index = with_inferred_freq(frame.index)

    raw_y = frame[d.target_col].astype(float)
    cleaned_y, outlier_flag = clean_training_target(raw_y, frame, cfg)
    y = apply_transform(cleaned_y, f.transform, lam)
    y.name = "y"

    cols: dict[str, np.ndarray] = {}

    # Dynamic exogenous regressors passed straight through (`exog` + `future_covariates` +
    # `past_covariates`, must exist in the series).
    for name in f.dynamic_covariates:
        if name not in frame:
            raise ConfigError(f"exog column '{name}' not found in series")
        cols[name] = frame[name].astype(float).to_numpy()

    # Piecewise degree-day splines (HDD & CDD) for declared temperature covariates.
    for name, base_temp in f.degree_day_cols.items():
        if name in cols:
            t_arr = cols[name]
            t_base = float(base_temp)
            cols[f"hdd_{name}"] = np.maximum(0.0, t_base - t_arr)
            cols[f"cdd_{name}"] = np.maximum(0.0, t_arr - t_base)

    # Holiday flag from the canonical calendar (parity with BQML).
    if f.holidays:
        idx_dt = pd.DatetimeIndex(frame.index)
        hol = holiday_frame(cfg, dates=idx_dt)
        holiday_days = set(hol["ds"].to_numpy())
        cols["is_holiday"] = np.isin(idx_dt.normalize().to_numpy(), list(holiday_days)).astype(
            float
        )
        if f.holiday_window is not None and f.holiday_window.enabled:
            cols.update(build_holiday_window_features(idx_dt, hol, f.holiday_window))

    # Fourier seasonality terms (yearly), for ML models.
    if f.fourier:
        cols.update(_fourier_terms(pd.DatetimeIndex(frame.index), d.freq, order=3))

    # X-13 style trading-day / calendar composition terms.
    if f.trading_days:
        cols.update(_trading_day_terms(pd.DatetimeIndex(frame.index), d.freq))

    # Step dummy for one detected regime change (see `level_shift_step`).
    if f.level_shift:
        cols["level_shift"] = level_shift_step(y)

    # Similarity cluster membership and medoid proximity features (fold-safe).
    if f.similarity_cluster_feature:
        if "similarity_cluster_id" in frame.columns:
            cols["similarity_cluster_id"] = _parse_similarity_cluster_col(
                frame["similarity_cluster_id"]
            ).to_numpy(dtype=float)
        else:
            cols["similarity_cluster_id"] = np.zeros(len(frame), dtype=float)
        if "similarity_to_medoid" in frame.columns:
            cols["similarity_to_medoid"] = (
                pd.to_numeric(frame["similarity_to_medoid"], errors="coerce")
                .fillna(1.0)
                .to_numpy(dtype=float)
            )
        else:
            cols["similarity_to_medoid"] = np.ones(len(frame), dtype=float)

    # Outlier dummy when outlier_policy == "flag".
    if outlier_flag is not None:
        cols["is_outlier"] = outlier_flag

    # Lagged covariates. Only ever built from a declared dynamic covariate column — `FeaturesConfig`
    # has already rejected a name that is not in `dynamic_covariates`, so the lookup cannot miss.
    for name, lags in exog_lags.items():
        for lag in lags:
            cols[f"{name}_lag_{lag}"] = frame[name].astype(float).shift(lag).to_numpy()

    if not cols:
        return y, None
    X = pd.DataFrame(cols, index=frame.index)

    if exog_lags:
        head = max(lag for lags in exog_lags.values() for lag in lags)
        X, y = X.iloc[head:], y.iloc[head:]

    return y, X


def _align_timestamps_to_target_index(
    values: pd.Series | pd.Index,
    target_index: pd.DatetimeIndex,
) -> pd.DatetimeIndex:
    """Parse ``values`` and match timezone awareness and nanosecond unit to ``target_index``."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            idx = pd.DatetimeIndex(pd.to_datetime(values, errors="coerce"))
    except (ValueError, FutureWarning):
        idx = pd.DatetimeIndex(pd.to_datetime(values, utc=True, errors="coerce"))
    if target_index.tz is None:
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
    elif idx.tz is None:
        idx = idx.tz_localize(target_index.tz)
    elif str(idx.tz) != str(target_index.tz):
        idx = idx.tz_convert(target_index.tz)
    return idx.as_unit("ns")


def build_future_features(
    y: pd.Series,
    X: pd.DataFrame | None,
    cfg: RunConfig,
    *,
    horizon: int | None = None,
    future_covariates_df: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """The design frame for the forecast horizon, indexed by the *future* dates."""
    if X is None:
        return None
    d, f = cfg.data, cfg.features
    h = horizon if horizon is not None else d.horizon
    future = pd.date_range(start=y.index[-1], periods=h + 1, freq=d.freq)[1:].as_unit("ns")

    known: dict[str, np.ndarray] = {}
    if f.holidays:
        hol = holiday_frame(cfg, dates=future)
        holiday_days = set(hol["ds"].to_numpy())
        known["is_holiday"] = np.isin(future.normalize().to_numpy(), list(holiday_days)).astype(
            float
        )
        if f.holiday_window is not None and f.holiday_window.enabled:
            known.update(build_holiday_window_features(future, hol, f.holiday_window))
    if f.fourier:
        known.update(_fourier_terms(future, d.freq, order=3))
    if f.trading_days:
        known.update(_trading_day_terms(future, d.freq))
    if f.level_shift and "level_shift" in X.columns:
        known["level_shift"] = np.full(h, float(X["level_shift"].to_numpy()[-1]))
    if f.similarity_cluster_feature:
        if "similarity_cluster_id" in X.columns:
            known["similarity_cluster_id"] = np.full(
                h, float(X["similarity_cluster_id"].to_numpy()[-1])
            )
        if "similarity_to_medoid" in X.columns:
            known["similarity_to_medoid"] = np.full(
                h, float(X["similarity_to_medoid"].to_numpy()[-1])
            )
    if "is_outlier" in X.columns:
        known["is_outlier"] = np.zeros(h, dtype=float)

    # Recency stand-in for the columns we cannot know: the last `h` observed rows.
    tail_rows = np.clip(np.arange(len(X) - h, len(X)), 0, len(X) - 1)
    tail = X.iloc[tail_rows]

    if future_covariates_df is not None and not future_covariates_df.empty:
        fut_dcol = next(
            (
                cand
                for cand in (d.date_col, "ds", "forecast_date", "date")
                if cand in future_covariates_df.columns
            ),
            None,
        )
        aligned_fut: pd.DataFrame | None = None
        if fut_dcol is not None:
            tmp_fut = future_covariates_df.copy()
            aligned_idx = _align_timestamps_to_target_index(tmp_fut[fut_dcol], future)
            valid_mask = aligned_idx.notna()
            tmp_fut = tmp_fut.loc[valid_mask].copy()
            tmp_fut.index = aligned_idx[valid_mask]
            tmp_fut = tmp_fut[~tmp_fut.index.duplicated(keep="last")]
            aligned_fut = tmp_fut.reindex(future)
        elif isinstance(future_covariates_df.index, pd.DatetimeIndex):
            tmp_fut = future_covariates_df.copy()
            aligned_idx = _align_timestamps_to_target_index(tmp_fut.index, future)
            valid_mask = aligned_idx.notna()
            tmp_fut = tmp_fut.loc[valid_mask].copy()
            tmp_fut.index = aligned_idx[valid_mask]
            tmp_fut = tmp_fut[~tmp_fut.index.duplicated(keep="last")]
            aligned_fut = tmp_fut.reindex(future)

        for name in f.known_future_covariates:
            if name not in future_covariates_df.columns:
                continue
            if aligned_fut is not None:
                vals = pd.to_numeric(aligned_fut[name], errors="coerce").to_numpy(dtype=float)
                if np.any(np.isfinite(vals)):
                    fallback = (
                        tail[name].to_numpy(dtype=float)
                        if name in tail.columns
                        else np.zeros(h, dtype=float)
                    )
                    known[name] = np.where(np.isfinite(vals), vals, fallback)
            elif len(future_covariates_df) >= h:
                known[name] = future_covariates_df[name].to_numpy(dtype=float)[:h]

    if f.degree_day_cols:
        for name, base_temp in f.degree_day_cols.items():
            if name in known:
                t_arr = known[name]
            elif name in tail.columns:
                t_arr = tail[name].to_numpy(dtype=float)
            else:
                continue
            t_base = float(base_temp)
            known[f"hdd_{name}"] = np.maximum(0.0, t_base - t_arr)
            known[f"cdd_{name}"] = np.maximum(0.0, t_arr - t_base)

    if f.exog_lags:
        steps = np.arange(len(X), len(X) + h)
        for name, lags in f.exog_lags.items():
            wanted = [lag for lag in lags if f"{name}_lag_{lag}" in X.columns]
            if not wanted:
                continue
            column = X[name].to_numpy(dtype=float)
            forward = known[name] if name in known else column[tail_rows]
            source = np.concatenate([column, forward])
            for lag in wanted:
                known[f"{name}_lag_{lag}"] = source[np.clip(steps - lag, 0, len(source) - 1)]

    cols = {
        name: known[name] if name in known else tail[name].to_numpy(dtype=float)
        for name in X.columns
    }
    return pd.DataFrame(cols, index=future)


def compute_degree_days_df(
    df: pd.DataFrame,
    degree_day_cols: Mapping[str, float],
) -> pd.DataFrame:
    """Append Heating Degree-Day (``hdd_<col>``) and Cooling Degree-Day (``cdd_<col>``) columns.

    For each ``(col, base_temp)`` entry in ``degree_day_cols``:
    - ``hdd_<col> = max(0, base_temp - df[col])``
    - ``cdd_<col> = max(0, df[col] - base_temp)``
    """
    out = df.copy()
    for name, base_temp in degree_day_cols.items():
        if name not in out.columns:
            raise ConfigError(f"degree_day_cols column '{name}' not found in DataFrame")
        t_arr = pd.to_numeric(out[name], errors="coerce").to_numpy(dtype=float)
        t_base = float(base_temp)
        out[f"hdd_{name}"] = np.maximum(0.0, t_base - t_arr)
        out[f"cdd_{name}"] = np.maximum(0.0, t_arr - t_base)
    return out


def _fourier_terms(index: pd.DatetimeIndex, freq: str, order: int) -> dict[str, np.ndarray]:
    """Sine/cosine Fourier features for seasonal cycles (pure).

    Computes ``t`` in days since epoch (`nanos / (24 * 3600 * 1e9)`):
    - Daily, weekly, monthly, and quarterly frequencies use the physical annual period in days
      (`365.25` days) so harmonics $k = 1 \\dots \\text{order}$ represent true annual, semi-annual,
      and 4-month cycles regardless of sampling cadence.
    - Sub-daily hourly frequencies (`h` / `H`) encode multi-seasonal harmonics across the ``order``
      pairs: diurnal $24\\text{h}$ fundamental ($P_d = 1.0$ day, $k = 1$), semi-diurnal
      $12\\text{h}$ double-peak ($P_d = 1.0$ day, $k = 2$), and weekly $168\\text{h}$ cycle
      ($P_w = 7.0$ days).
    """
    nanos = index.to_numpy(dtype="datetime64[ns]").astype("int64")
    t = nanos.astype(float) / (24 * 3600 * 1e9)
    f_norm = str(freq).strip().upper()
    out: dict[str, np.ndarray] = {}
    if f_norm in ("H", "1H", "BH"):
        harmonic_specs = (
            (1.0, 1.0),  # 24h diurnal fundamental
            (2.0, 1.0),  # 12h semi-diurnal double-peak
            (1.0, 7.0),  # 168h weekly cycle
        )
        for k in range(1, order + 1):
            mult, period_days = (
                harmonic_specs[k - 1] if k <= len(harmonic_specs) else (float(k), 7.0)
            )
            ang = 2.0 * np.pi * mult * t / period_days
            out[f"fourier_sin_{k}"] = np.sin(ang)
            out[f"fourier_cos_{k}"] = np.cos(ang)
        return out

    period = (
        365.25 if f_norm.startswith(("D", "B", "W", "M", "Q")) else float(periods_per_year(freq))
    )
    for k in range(1, order + 1):
        ang = 2.0 * np.pi * k * t / period
        out[f"fourier_sin_{k}"] = np.sin(ang)
        out[f"fourier_cos_{k}"] = np.cos(ang)
    return out
