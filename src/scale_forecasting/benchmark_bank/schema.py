"""Benchmark dataset and specification value objects (Layer-1 leaf)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class BenchmarkSpec:
    """Ground-truth mathematical specification for one canonical DGP benchmark panel."""

    name: str
    title: str
    description: str
    freq: str
    horizon: int
    n_series: int
    history_length: int
    expected_regime: str  # "smooth" | "erratic" | "intermittent" | "lumpy" | "cold_start"
    non_negative: bool = True
    integer_valued: bool = False
    heteroskedastic: bool = False
    true_transform: str = "none"  # "none" | "log1p" | "boxcox"
    true_covariates: tuple[str, ...] = ()
    decoy_covariates: tuple[str, ...] = ()
    static_covariates: tuple[str, ...] = ()
    hierarchy_id_cols: tuple[str, ...] = ()
    censored_col: str | None = None
    has_horizon_crossover: bool = False
    crossover_step: int | None = None
    has_structural_break: bool = False
    has_anomalies: bool = False
    has_cold_start: bool = False
    needs_regime_routing: bool = False
    prefers_global_pooling: bool = False
    recommended_goal: str = "accuracy"  # "accuracy" | "probabilistic" | "service_level" | "fast"
    optimal_quantile: float | None = None
    lead_time: int | None = None
    already_optimal_at_pass_1: bool = False
    expected_autofocus_actions: tuple[str, ...] = ()
    seed: int = 20261014

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        raw = asdict(self)
        for k, v in list(raw.items()):
            if isinstance(v, tuple):
                raw[k] = list(v)
        return raw


@dataclass(frozen=True)
class BenchmarkDataset:
    """A generated DGP benchmark panel paired with its ground-truth spec and oracle expectations.

    Attributes:
        spec: The :class:`BenchmarkSpec` describing the ground-truth DGP properties.
        df: Historical panel (`ts_id`, `ds`, `y`, plus any static/dynamic covariates).
        future_df: Future covariate rows over the forecast horizon (`ts_id`, `ds`, and dynamic
            covariates) when exogenous drivers exist, or an empty DataFrame for univariate panels.
        oracle_future_df: Exact noise-free conditional expectation (`ts_id`, `ds`, `horizon_step`,
            `oracle_yhat`, `y_realized`) over the forecast horizon $h = 1 \\dots H$.
    """

    spec: BenchmarkSpec
    df: pd.DataFrame
    future_df: pd.DataFrame
    oracle_future_df: pd.DataFrame

    @property
    def panel_df(self) -> pd.DataFrame:
        """Alias for ``self.df`` (the historical + exogenous panel DataFrame)."""
        return self.df

    @property
    def full_panel_with_future_covariates(self) -> pd.DataFrame:
        """Return historical rows concatenated with future covariate rows (`y = NaN` in future)."""
        if self.future_df.empty:
            return self.df.copy()
        fut = self.future_df.copy()
        if "y" not in fut.columns:
            fut["y"] = float("nan")
        cols = list(self.df.columns)
        for c in cols:
            if c not in fut.columns:
                fut[c] = None
        return pd.concat([self.df, fut[cols]], ignore_index=True)

    def summary_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly summary of the benchmark spec and generated row counts."""
        d = self.spec.to_dict()
        d["n_hist_rows"] = len(self.df)
        d["n_future_rows"] = len(self.future_df)
        d["n_oracle_rows"] = len(self.oracle_future_df)
        d["columns"] = list(self.df.columns)
        return d


@dataclass(frozen=True)
class PublicBenchmarkSpec:
    """Metadata, citation, license, and source URLs for a public open-data benchmark.

    Raw external datasets are **never** rehosted in this repository; `fetch_public_benchmark`
    downloads them on demand into an ephemeral local cache
    (`~/.cache/scale_forecasting/public_benchmarks`) and converts them into a standard
    :class:`BenchmarkDataset` with held-out ground truth in ``oracle_future_df``.
    """

    name: str
    title: str
    domain: str
    freq: str
    horizon: int
    default_n_series: int
    license: str
    citation: str
    homepage_url: str
    source_urls: tuple[str, ...]
    future_covariates: tuple[str, ...] = ()
    past_covariates: tuple[str, ...] = ()
    static_covariates: tuple[str, ...] = ()
    hierarchy_id_cols: tuple[str, ...] = ()
    sha256_by_url: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dictionary."""
        raw = asdict(self)
        for k, v in list(raw.items()):
            if isinstance(v, tuple):
                raw[k] = list(v)
        return raw
