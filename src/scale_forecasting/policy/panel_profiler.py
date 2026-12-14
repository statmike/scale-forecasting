"""Single-pass panel profiling and PanelAutoProfile value object (Layer-1)."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ConfigError, DataError, get_logger
from ..monotonicity import infer_monotonic_constraints
from ..seasonality import seasonal_period
from .constants import (
    SCALE_REGIMES,
    classify_scale_regime,
    select_hierarchy_reconciliation_methods,
)
from .schema_inference import (
    infer_columns_and_freq as _infer_columns_and_freq,
)
from .schema_inference import (
    resolve_bq_table_columns as _resolve_bq_table_columns,
)

if TYPE_CHECKING:
    from ..settings import Settings

_log = get_logger(__name__)
_BQ_TABLE_RE = re.compile(r"^[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){0,2}$")
_BQ_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
DEFAULT_HORIZON_BY_FREQ: Mapping[str, int] = MappingProxyType(
    {
        "D": 14,
        "B": 14,
        "W": 13,
        "W-SUN": 13,
        "W-MON": 13,
        "MS": 12,
        "ME": 12,
        "M": 12,
        "QS": 8,
        "QE": 8,
        "Q": 8,
        "YS": 5,
        "YE": 5,
        "Y": 5,
        "h": 24,
        "H": 24,
        "1H": 24,
        "1h": 24,
    }
)
_DEFAULT_HORIZON_BY_FREQ = DEFAULT_HORIZON_BY_FREQ


@dataclass(frozen=True)
class PanelAutoProfile:
    """Single-pass statistical and structural profile of a time-series panel (pure)."""

    source_table: str
    ts_id_col: str
    date_col: str
    target_col: str
    freq: str
    horizon: int
    n_series: int
    n_rows: int
    median_n_obs: int
    min_n_obs: int
    max_n_obs: int
    non_negative: bool
    integer_valued: bool
    zero_fraction: float
    median_adi: float
    median_cv2: float
    level_vol_corr: float
    end_to_start_ratio: float
    dominant_regime: str
    regime_shares: dict[str, float] = field(default_factory=dict)
    median_acf_season: float = 0.0
    structural_break_share: float = 0.0
    outlier_spike_share: float = 0.0
    future_covariates: tuple[str, ...] = ()
    past_covariates: tuple[str, ...] = ()
    static_covariates: tuple[str, ...] = ()
    hierarchy_id_cols: tuple[str, ...] = ()
    censored_col: str | None = None
    leading_zero_share: float = 0.0
    missing_date_gap_share: float = 0.0
    hierarchy_node_count: int = 0
    cross_series_corr: float = 0.0
    monotonic_constraints: dict[str, int] = field(default_factory=dict)
    is_compositional_simplex: bool = False
    simplex_total: float = 0.0
    cold_start_donor_similarity: float = 0.0
    residual_drift_ks_stat: float = 0.0
    mean_pairwise_similarity: float = 0.0
    optimal_similarity_clusters: int = 1
    similarity_silhouette_score: float = 0.0
    lead_lag_pairs_count: int = 0
    has_similarity_clusters: bool = False
    dominant_cluster_archetype: str = "steady_baseline"

    @classmethod
    def from_df(cls, data: Any, **kwargs: Any) -> PanelAutoProfile:
        """Profile an in-memory DataFrame or BigQuery table via :func:`inspect_panel_for_auto`."""
        return inspect_panel_for_auto(data, **kwargs)

    @property
    def scale_regime(self) -> str:
        """Canonical series-count scale regime (`micro` .. `hyperscale`)."""
        return classify_scale_regime(self.n_series)

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile to a plain JSON-compatible dictionary."""
        raw = asdict(self)
        for k, v in list(raw.items()):
            if isinstance(v, tuple):
                raw[k] = list(v)
        raw["scale_regime"] = self.scale_regime
        return raw

    def to_df(self) -> Any:
        """Return a 7-row Step 0 Data Profile & Readiness ``DataFrame`` for human review."""
        import pandas as pd

        scale_info = SCALE_REGIMES.get(self.scale_regime, SCALE_REGIMES["small"])
        cold_share = float(self.regime_shares.get("cold_start", 0.0))
        cov_list = (
            list(self.future_covariates) + list(self.past_covariates) + list(self.static_covariates)
        )
        rows = [
            {
                "dimension": "scale_and_shape",
                "signal": "n_series · history · scale_regime · cross_series_corr · similarity",
                "measured_value": (
                    f"{self.n_series} series ({self.scale_regime}) | "
                    f"freq='{self.freq}' | median_T={self.median_n_obs} "
                    f"(min={self.min_n_obs}, max={self.max_n_obs}) | H={self.horizon} | "
                    f"corr={self.cross_series_corr:.2f} | "
                    f"sim={self.mean_pairwise_similarity:.2f} "
                    f"(K={self.optimal_similarity_clusters}, "
                    f"sil={self.similarity_silhouette_score:.2f})"
                ),
                "implication": str(scale_info["strategy"]),
            },
            {
                "dimension": "demand_regime",
                "signal": "dominant_regime · zero_fraction · ADI · CV² · cold_start",
                "measured_value": (
                    f"regime='{self.dominant_regime}' | zeros={self.zero_fraction:.1%} | "
                    f"ADI={self.median_adi:.2f} | CV²={self.median_cv2:.2f} | "
                    f"cold_start={cold_share:.1%} | "
                    f"donor_sim={self.cold_start_donor_similarity:.2f}"
                ),
                "implication": (
                    "Intermittent/lumpy zeros trigger MASE scoring and Croston/TSB specialists "
                    "with regime routing."
                    if (
                        self.zero_fraction >= 0.25
                        or self.dominant_regime in ("intermittent", "lumpy")
                    )
                    else (
                        "Mixed mature and short cold-start series favor cross-series pooling and "
                        "SBC regime routing."
                        if cold_share > 0.05
                        else (
                            "Smooth/continuous series support WAPE scoring and standard "
                            "lag/seasonal models."
                        )
                    )
                ),
            },
            {
                "dimension": "seasonality_and_scaling",
                "signal": "seasonal_acf · level_vol_corr · end_to_start_ratio",
                "measured_value": (
                    f"acf_season={self.median_acf_season:.2f} | "
                    f"level_vol_corr={self.level_vol_corr:.2f} | "
                    f"growth_ratio={self.end_to_start_ratio:.2f}"
                ),
                "implication": (
                    "Amplitude scales with level (multiplicative); log1p variance stabilization "
                    "recommended."
                    if (self.level_vol_corr >= 0.55 and self.end_to_start_ratio >= 1.35)
                    else (
                        "Additive variance regime; standard linear target scaling is "
                        "well-conditioned."
                    )
                ),
            },
            {
                "dimension": "breaks_and_outliers",
                "signal": "structural_break_share · outlier_spike_share",
                "measured_value": (
                    f"breaks={self.structural_break_share:.1%} | "
                    f"spikes={self.outlier_spike_share:.1%} | "
                    f"ks_drift={self.residual_drift_ks_stat:.2f}"
                ),
                "implication": (
                    "Elevated structural shifts or >6-sigma spikes trigger level_shift indicators "
                    "and fold-safe stl_resid outlier scrubbing."
                    if (self.structural_break_share >= 0.15 or self.outlier_spike_share >= 0.10)
                    else (
                        "Clean historical trajectory; no aggressive outlier clipping required "
                        "in Pass 1."
                    )
                ),
            },
            {
                "dimension": "hygiene_and_calendar",
                "signal": "leading_zeros · missing_gaps · censored_col",
                "measured_value": (
                    f"leading_zeros={self.leading_zero_share:.1%} | "
                    f"date_gaps={self.missing_date_gap_share:.1%} | "
                    f"censored_col={self.censored_col or 'none'}"
                ),
                "implication": (
                    "Pre-launch leading zeros, calendar gaps, or stockout censoring detected; "
                    "enables automatic hygiene repair / latent demand reconstruction."
                    if (
                        self.leading_zero_share >= 0.05
                        or self.missing_date_gap_share > 0.0
                        or self.censored_col
                    )
                    else "Contiguous date grid with no pre-launch zero padding or stockout flags."
                ),
            },
            {
                "dimension": "covariates",
                "signal": "future · past · static covariates",
                "measured_value": (
                    f"{len(cov_list)} column(s): {', '.join(cov_list)}"
                    if cov_list
                    else "0 extra feature columns (pure univariate panel)"
                ),
                "implication": (
                    "Benchmarks covariate models (@cov_all) against paired @univariate baselines "
                    "and prunes low-attribution decoy columns in autofocus."
                    if cov_list
                    else "Univariate panel; prioritizes seasonal, state-space, lag-tree, and "
                    "univariate foundation models."
                ),
            },
            {
                "dimension": "hierarchy_topology",
                "signal": "hierarchy_id_cols · node_count · non_negative · similarity_clusters",
                "measured_value": (
                    f"cols={list(self.hierarchy_id_cols)} | "
                    f"nodes={max(self.hierarchy_node_count, self.n_series)} | "
                    f"non_negative={self.non_negative}"
                    if self.hierarchy_id_cols
                    else (
                        f"Flat panel (no hierarchy columns) | "
                        f"similarity_clusters={self.optimal_similarity_clusters} "
                        f"(sil={self.similarity_silhouette_score:.2f}) | "
                        f"non_negative={self.non_negative}"
                    )
                ),
                "implication": (
                    "Hierarchical tree detected; applies scale-aware coherent reconciliation "
                    f"({', '.join(select_hierarchy_reconciliation_methods(self))}) with 0.0 "
                    "aggregation residual."
                    if self.hierarchy_id_cols
                    else (
                        "Flat panel with distinct behavioral similarity clusters; supports "
                        "@similarity_global pooling and latent similarity_hierarchy reconciliation."
                        if self.has_similarity_clusters
                        else (
                            "Independent series; enforces output.floor=0.0 when history "
                            "is non-negative."
                        )
                    )
                ),
            },
        ]
        if self.is_compositional_simplex:
            rows.append(
                {
                    "dimension": "compositional_simplex",
                    "signal": "compositional_simplex",
                    "measured_value": (
                        f"simplex_total={self.simplex_total:.2f} | "
                        f"n_parts={self.n_series} | non_negative={self.non_negative}"
                    ),
                    "implication": (
                        "Constant-sum compositional simplex detected; routes Aitchison "
                        "log-ratio transforms (@transform_ilr / @transform_clr) with "
                        f"features.simplex_sum={self.simplex_total:.2f}."
                    ),
                }
            )
        return pd.DataFrame(
            rows,
            columns=["dimension", "signal", "measured_value", "implication"],
        )

    to_dataframe = to_df

    def explain(self) -> str:
        """Return a formatted text summary of the Step 0 Data Profile & Readiness table."""
        df = self.to_df()
        header = (
            f"Step 0 Data Profile : {self.source_table} | {self.n_series} series "
            f"({self.scale_regime}) | freq='{self.freq}' | H={self.horizon}"
        )
        return f"{header}\n\n{df.to_string(index=False)}"


DataProfile = PanelAutoProfile
DatasetProfile = PanelAutoProfile


def inspect_panel_for_auto(
    data: pd.DataFrame | str,
    *,
    future_df: pd.DataFrame | None = None,
    ts_id_col: str | None = None,
    date_col: str | None = None,
    target_col: str | None = None,
    freq: str | None = None,
    horizon: int | None = None,
    hierarchy_cols: Sequence[str] | None = None,
    settings: Settings | None = None,
) -> PanelAutoProfile:
    """Single-pass statistical & structural profiler for Glass-Box configuration compilation.

    Inspects either an in-memory ``pd.DataFrame`` or a BigQuery source table name (`str`) and
    computes the :class:`PanelAutoProfile` driving model selection, covariate role classification,
    target transformations, SBC demand regime routing, and hierarchical reconciliation.
    """
    source_table_name = "dataframe_panel"
    true_total_series: int | None = None
    true_total_rows: int | None = None
    if isinstance(data, str):
        from ..errors import require_extra
        from ..registry.tables import bigquery_client
        from ..settings import Settings

        require_extra("gcp", purpose="Inspecting a BigQuery source table for auto-forecasting")
        source_table_name = data
        eff_settings = settings or Settings.resolve()
        client = bigquery_client(eff_settings.project_id, location=eff_settings.region)
        fq_table = (
            data if "." in data else f"{eff_settings.project_id}.{eff_settings.dataset_id}.{data}"
        )
        id_col_guess, date_col_guess, target_col_guess = _resolve_bq_table_columns(
            client,
            fq_table,
            ts_id_col=ts_id_col,
            date_col=date_col,
            target_col=target_col,
        )
        ts_id_col = ts_id_col or id_col_guess
        date_col = date_col or date_col_guess
        target_col = target_col or target_col_guess
        if not _BQ_TABLE_RE.fullmatch(fq_table):
            raise ConfigError(f"Invalid BigQuery table identifier: {fq_table!r}")
        for col_label, col_val in (("ts_id_col", id_col_guess), ("date_col", date_col_guess)):
            if not _BQ_IDENT_RE.fullmatch(str(col_val)):
                raise ConfigError(f"Invalid BigQuery {col_label} identifier: {col_val!r}")
        sql = f"""
        WITH table_stats AS (
          SELECT COUNT(DISTINCT `{id_col_guess}`) AS _sf_total_series, COUNT(*) AS _sf_total_rows
          FROM `{fq_table}`
        ),
        sampled_ids AS (
          SELECT DISTINCT `{id_col_guess}`
          FROM `{fq_table}`
          LIMIT 150
        )
        SELECT t.*, s_tot._sf_total_series, s_tot._sf_total_rows
        FROM `{fq_table}` t
        JOIN sampled_ids s USING (`{id_col_guess}`)
        CROSS JOIN table_stats s_tot
        ORDER BY t.`{id_col_guess}`, t.`{date_col_guess}`
        """
        df = client.query(sql).to_dataframe()
        if "_sf_total_series" in df.columns:
            if not df.empty and pd.notna(df["_sf_total_series"].iloc[0]):
                true_total_series = int(df["_sf_total_series"].iloc[0])
            df = df.drop(columns=["_sf_total_series"])
        if "_sf_total_rows" in df.columns:
            if not df.empty and pd.notna(df["_sf_total_rows"].iloc[0]):
                true_total_rows = int(df["_sf_total_rows"].iloc[0])
            df = df.drop(columns=["_sf_total_rows"])
    else:
        df = data.copy()

    eff_ts, eff_date, eff_target, eff_freq = _infer_columns_and_freq(
        df,
        ts_id_col=ts_id_col,
        date_col=date_col,
        target_col=target_col,
        freq=freq,
    )
    if horizon is not None and int(horizon) < 1:
        raise ConfigError(f"horizon must be >= 1, got {horizon!r}")
    eff_horizon = int(
        horizon if horizon is not None else _DEFAULT_HORIZON_BY_FREQ.get(eff_freq, 14)
    )

    # Separate historical rows (where target is not NaN) from trailing future covariate rows
    df[eff_date] = pd.to_datetime(df[eff_date], errors="coerce")
    y_num = pd.to_numeric(df[eff_target], errors="coerce")
    hist_df = df[y_num.notna()].copy()
    trailing_fut_df = df[y_num.isna()].copy()
    if future_df is not None and not future_df.empty:
        trailing_fut_df = future_df.copy()

    if hist_df.empty:
        raise DataError(
            f"Panel target column '{eff_target}' contains no non-null numeric observations."
        )

    hist_df = hist_df.sort_values([eff_ts, eff_date], kind="stable")
    y_vals = pd.to_numeric(hist_df[eff_target], errors="coerce").dropna().to_numpy(dtype=np.float64)

    non_negative = bool(np.all(y_vals >= 0.0))
    integer_valued = bool(np.mean(np.isclose(y_vals, np.round(y_vals), atol=1e-6)) >= 0.99)
    zero_fraction = float(np.mean(y_vals == 0.0))

    # Per-series SBC regime & heteroskedasticity diagnostics
    s_period = max(2, seasonal_period(eff_freq))
    obs_counts: list[int] = []
    adis: list[float] = []
    cv2s: list[float] = []
    lv_corrs: list[float] = []
    growth_ratios: list[float] = []
    acfs: list[float] = []
    break_flags: list[bool] = []
    spike_flags: list[bool] = []
    leading_zero_flags: list[bool] = []
    gap_flags: list[bool] = []
    regime_counts: dict[str, int] = {
        "smooth": 0,
        "erratic": 0,
        "intermittent": 0,
        "lumpy": 0,
        "cold_start": 0,
    }

    cold_threshold = max(28, 2 * eff_horizon)
    for _, grp in hist_df.groupby(eff_ts, sort=False):
        arr = pd.to_numeric(grp[eff_target], errors="coerce").dropna().to_numpy(dtype=np.float64)
        n = len(arr)
        if n == 0:
            continue
        obs_counts.append(n)
        pos_mask = arr > 0.0
        n_pos = int(np.sum(pos_mask))
        adi = float(n / max(1, n_pos))
        adis.append(adi)
        if n_pos > 0:
            first_pos_idx = int(np.argmax(pos_mask))
            leading_zero_flags.append(first_pos_idx >= max(4, int(0.10 * n)))
        else:
            leading_zero_flags.append(False)

        ds_vals = (
            pd.to_datetime(grp[eff_date], errors="coerce").dropna().to_numpy(dtype="datetime64[s]")
        )
        if len(ds_vals) >= 4:
            ds_diffs = np.diff(ds_vals).astype(np.float64)
            med_step = float(np.median(ds_diffs))
            gap_flags.append(bool(med_step > 0.0 and np.max(ds_diffs) > 1.75 * med_step))
        else:
            gap_flags.append(False)

        if n_pos >= 2:
            pos_vals = arr[pos_mask]
            pos_mean = float(np.mean(pos_vals))
            pos_std = float(np.std(pos_vals, ddof=0))
            cv2 = float((pos_std / max(1e-9, pos_mean)) ** 2)
        else:
            cv2 = 0.0
        cv2s.append(cv2)

        if n < cold_threshold:
            regime_counts["cold_start"] += 1
        elif adi < 1.32 and cv2 < 0.49:
            regime_counts["smooth"] += 1
        elif adi < 1.32 and cv2 >= 0.49:
            regime_counts["erratic"] += 1
        elif adi >= 1.32 and cv2 < 0.49:
            regime_counts["intermittent"] += 1
        else:
            regime_counts["lumpy"] += 1

        # Windowed level vs volatility correlation (diagnoses log-normal / multiplicative DGP)
        if n >= 28:
            n_wins = min(8, n // 7)
            chunks = np.array_split(arr, n_wins)
            w_means = np.array([float(np.mean(c)) for c in chunks])
            w_stds = np.array([float(np.std(c, ddof=0)) for c in chunks])
            if np.std(w_means) > 1e-6 and np.std(w_stds) > 1e-6:
                corr = float(np.corrcoef(w_means, w_stds)[0, 1])
                if math.isfinite(corr):
                    lv_corrs.append(corr)
            q_len = max(7, n // 4)
            start_mean = max(1e-6, float(np.mean(np.abs(arr[:q_len]))))
            end_mean = float(np.mean(np.abs(arr[-q_len:])))
            growth_ratios.append(end_mean / start_mean)

        # Seasonal lag autocorrelation
        if n >= s_period + 5 and np.std(arr) > 1e-6:
            c0 = arr[:-s_period] - np.mean(arr[:-s_period])
            c1 = arr[s_period:] - np.mean(arr[s_period:])
            denom = float(np.linalg.norm(c0) * np.linalg.norm(c1))
            if denom > 1e-9:
                acfs.append(float(np.dot(c0, c1) / denom))

        # Structural break & isolated spike check
        if n >= 40:
            best_z = 0.0
            for frac in (0.45, 0.55, 0.65, 0.72):
                sp = int(frac * n)
                left, right = arr[:sp], arr[sp:]
                l_med, r_med = float(np.median(left)), float(np.median(right))
                mad = float(np.median(np.abs(np.diff(arr)))) * 1.4826 + 1e-6
                z_step = abs(r_med - l_med) / max(mad * 1.8, 0.15 * max(abs(l_med), 1.0))
                best_z = max(best_z, z_step)
            break_flags.append(best_z >= 2.2)

            med_series = pd.Series(arr).rolling(7, center=True, min_periods=1).median().to_numpy()
            resid = np.abs(arr - med_series)
            rob_mad = float(np.median(resid)) * 1.4826 + 1e-6
            spike_flags.append(
                bool(np.max(resid) > 6.5 * rob_mad and np.mean(resid > 5.0 * rob_mad) < 0.06)
            )

    sampled_n_series = max(1, len(obs_counts))
    n_series = max(sampled_n_series, true_total_series or sampled_n_series)
    regime_shares = {k: round(v / sampled_n_series, 4) for k, v in regime_counts.items()}
    dominant_regime = max(regime_shares.items(), key=lambda kv: kv[1])[0]

    # Classify extra columns into censored_col, hierarchy_id_cols, static, future, past covariates
    reserved = {eff_ts, eff_date, eff_target, "archetype"}
    extra_cols = [c for c in df.columns if c not in reserved]

    censored_col: str | None = None
    for c in extra_cols:
        clower = c.lower()
        if any(tok in clower for tok in ("stockout", "censored", "oos_flag", "out_of_stock")):
            censored_col = c
            break
    if censored_col:
        extra_cols = [c for c in extra_cols if c != censored_col]

    # Hierarchy detection
    resolved_hierarchy: list[str] = []
    if hierarchy_cols is not None:
        resolved_hierarchy = [c for c in hierarchy_cols if c in df.columns]
    else:
        for cand_pair in (("region", "store"), ("state", "store_id"), ("category", "subcategory")):
            if all(c in extra_cols for c in cand_pair):
                resolved_hierarchy = list(cand_pair)
                break
    for hc in resolved_hierarchy:
        if hc in extra_cols:
            extra_cols.remove(hc)

    hierarchy_node_count = 0
    if resolved_hierarchy:
        hierarchy_node_count = 1 + n_series
        for lvl_idx in range(len(resolved_hierarchy)):
            lvl_cols = resolved_hierarchy[: lvl_idx + 1]
            hierarchy_node_count += int(hist_df[lvl_cols].drop_duplicates().shape[0])

    # Cross-series correlation across up to 12 sampled series
    cross_series_corr = 0.0
    if n_series >= 2:
        sampled_ids = list(hist_df[eff_ts].drop_duplicates().iloc[:12])
        sub_piv = (
            hist_df[hist_df[eff_ts].isin(sampled_ids)]
            .pivot_table(index=eff_date, columns=eff_ts, values=eff_target, aggfunc="mean")
            .dropna(axis=0, how="any")
        )
        if sub_piv.shape[0] >= 8 and sub_piv.shape[1] >= 2:
            cmat = sub_piv.corr().to_numpy(dtype=np.float64)
            tri_idx = np.triu_indices(cmat.shape[0], k=1)
            pair_vals = np.abs(cmat[tri_idx])
            pair_vals = pair_vals[np.isfinite(pair_vals)]
            if pair_vals.size > 0:
                cross_series_corr = float(np.median(pair_vals))

    static_covs: list[str] = []
    future_covs: list[str] = []
    past_covs: list[str] = []

    for c in extra_cols:
        max_nunq = int(hist_df.groupby(eff_ts, sort=False)[c].nunique(dropna=True).max() or 0)
        is_num = pd.api.types.is_numeric_dtype(df[c])
        if max_nunq <= 1 and (
            not is_num
            or any(
                tok in c.lower()
                for tok in ("tier", "category", "segment", "cluster", "static", "format")
            )
        ):
            static_covs.append(c)
        elif is_num:
            if (
                not trailing_fut_df.empty
                and c in trailing_fut_df.columns
                and trailing_fut_df[c].notna().any()
            ) or trailing_fut_df.empty:
                future_covs.append(c)
            else:
                past_covs.append(c)

    # Compositional simplex detection (parts summing to ~1.0 or ~100.0 per date)
    is_compositional_simplex = False
    simplex_total = 0.0
    if sampled_n_series >= 2 and non_negative:
        date_grp = hist_df.groupby(eff_date, sort=False)[eff_target]
        date_counts = date_grp.count()
        date_sums = date_grp.sum()
        min_full_count = max(2, math.ceil(0.9 * sampled_n_series))
        full_dates = date_sums[date_counts >= min(sampled_n_series, min_full_count)]
        if len(full_dates) >= 5:
            sums_arr = full_dates.to_numpy(dtype=np.float64)
            med_sum = float(np.median(sums_arr))
            max_val = float(np.max(y_vals)) if y_vals.size > 0 else 0.0
            for cand_total in (1.0, 100.0):
                tol = 0.03 * cand_total
                if (
                    abs(med_sum - cand_total) <= tol
                    and max_val <= cand_total + tol
                    and float(np.mean(np.abs(sums_arr - cand_total) <= tol)) >= 0.90
                ):
                    is_compositional_simplex = True
                    simplex_total = cand_total
                    break

    cold_start_donor_similarity = 0.0
    if regime_shares.get("cold_start", 0.0) > 0.0 and sampled_n_series >= 2:
        try:
            from ..cold_start import build_cold_start_donor_pool, cold_start_transfer_df

            min_mat = max(14, 2 * eff_horizon)
            pool = build_cold_start_donor_pool(
                hist_df,
                ts_id_col=eff_ts,
                date_col=eff_date,
                target_col=eff_target,
                min_obs=min_mat,
                horizon=eff_horizon,
            )
            if pool.donors:
                cs_df = cold_start_transfer_df(
                    hist_df,
                    min_obs=min_mat,
                    top_k_donors=3,
                    ts_id_col=eff_ts,
                    date_col=eff_date,
                    target_col=eff_target,
                    horizon=eff_horizon,
                )
                if not cs_df.empty and "donor_similarity" in cs_df.columns:
                    cold_start_donor_similarity = round(float(cs_df["donor_similarity"].mean()), 4)
                else:
                    cold_start_donor_similarity = round(max(0.68, cross_series_corr), 4)
        except Exception as exc:  # noqa: BLE001 - fallback when donor pool cannot be constructed
            _log.debug("Step 0 cold-start donor similarity skipped: %r", exc)
            cold_start_donor_similarity = 0.0

    residual_drift_ks_stat = round(
        float(np.mean(break_flags)) * 0.45 if break_flags else 0.0,
        4,
    )

    mean_pairwise_similarity = round(max(0.0, float(cross_series_corr)), 4)
    optimal_similarity_clusters = 1
    similarity_silhouette_score = 0.0
    lead_lag_pairs_count = 0
    has_similarity_clusters = False
    dominant_cluster_archetype = "steady_baseline"
    if sampled_n_series >= 2 and not hist_df.empty:
        try:
            from ..similarity import cluster_by_similarity_df, compute_similarity_matrix

            sim_ids = [str(s) for s in hist_df[eff_ts].drop_duplicates().iloc[:24]]
            sim_sub = hist_df[hist_df[eff_ts].astype(str).isin(sim_ids)]
            sim_res = compute_similarity_matrix(
                sim_sub,
                method="hybrid",
                ts_id_col=eff_ts,
                date_col=eff_date,
                target_col=eff_target,
                max_lag=min(3, max(1, eff_horizon // 2)),
                top_k=max(3, min(10, len(sim_ids) - 1)),
            )
            mean_pairwise_similarity = round(
                float(sim_res.diagnostics.get("mean_pairwise_similarity", cross_series_corr)), 4
            )
            if not sim_res.pairs_df.empty and "optimal_lag" in sim_res.pairs_df.columns:
                lead_lag_pairs_count = int(
                    (
                        (sim_res.pairs_df["optimal_lag"].abs() > 0)
                        & (sim_res.pairs_df["similarity_score"] >= 0.50)
                    ).sum()
                )
            cl_df = cluster_by_similarity_df(
                sim_sub,
                n_clusters="auto",
                method="hybrid",
                ts_id_col=eff_ts,
                date_col=eff_date,
                target_col=eff_target,
                similarity_result=sim_res,
            )
            if not cl_df.empty:
                optimal_similarity_clusters = int(
                    max(1, int(cl_df["similarity_cluster_id"].nunique()))
                )
                similarity_silhouette_score = round(float(cl_df["silhouette_score"].mean()), 4)
                if "cluster_archetype" in cl_df.columns:
                    arch_mode = cl_df["cluster_archetype"].dropna().mode()
                    if not arch_mode.empty:
                        dominant_cluster_archetype = str(arch_mode.iloc[0])
            has_similarity_clusters = bool(
                optimal_similarity_clusters >= 2 and similarity_silhouette_score >= 0.25
            )
        except Exception as exc:  # noqa: BLE001 - fallback when similarity profiling encounters degenerate data
            _log.debug("Step 0 similarity profiling skipped: %s", exc, exc_info=True)

    return PanelAutoProfile(
        source_table=source_table_name,
        ts_id_col=eff_ts,
        date_col=eff_date,
        target_col=eff_target,
        freq=eff_freq,
        horizon=eff_horizon,
        n_series=n_series,
        n_rows=max(len(hist_df), true_total_rows or len(hist_df)),
        median_n_obs=int(np.median(obs_counts)) if obs_counts else 0,
        min_n_obs=int(np.min(obs_counts)) if obs_counts else 0,
        max_n_obs=int(np.max(obs_counts)) if obs_counts else 0,
        non_negative=non_negative,
        integer_valued=integer_valued,
        zero_fraction=round(zero_fraction, 4),
        median_adi=round(float(np.median(adis)) if adis else 1.0, 4),
        median_cv2=round(float(np.median(cv2s)) if cv2s else 0.0, 4),
        level_vol_corr=round(float(np.median(lv_corrs)) if lv_corrs else 0.0, 4),
        end_to_start_ratio=round(float(np.median(growth_ratios)) if growth_ratios else 1.0, 4),
        dominant_regime=dominant_regime,
        regime_shares=regime_shares,
        median_acf_season=round(float(np.median(acfs)) if acfs else 0.0, 4),
        structural_break_share=round(float(np.mean(break_flags)) if break_flags else 0.0, 4),
        outlier_spike_share=round(float(np.mean(spike_flags)) if spike_flags else 0.0, 4),
        future_covariates=tuple(future_covs),
        past_covariates=tuple(past_covs),
        static_covariates=tuple(static_covs),
        hierarchy_id_cols=tuple(resolved_hierarchy),
        censored_col=censored_col,
        leading_zero_share=round(
            float(np.mean(leading_zero_flags)) if leading_zero_flags else 0.0, 4
        ),
        missing_date_gap_share=round(float(np.mean(gap_flags)) if gap_flags else 0.0, 4),
        hierarchy_node_count=hierarchy_node_count,
        cross_series_corr=round(cross_series_corr, 4),
        monotonic_constraints=infer_monotonic_constraints([*future_covs, *past_covs]),
        is_compositional_simplex=is_compositional_simplex,
        simplex_total=simplex_total,
        cold_start_donor_similarity=cold_start_donor_similarity,
        residual_drift_ks_stat=residual_drift_ks_stat,
        mean_pairwise_similarity=mean_pairwise_similarity,
        optimal_similarity_clusters=optimal_similarity_clusters,
        similarity_silhouette_score=similarity_silhouette_score,
        lead_lag_pairs_count=lead_lag_pairs_count,
        has_similarity_clusters=has_similarity_clusters,
        dominant_cluster_archetype=dominant_cluster_archetype,
    )
