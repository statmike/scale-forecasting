"""Temporal hierarchy specifications, summing matrices, aggregation, and coherence checks."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..errors import ConfigError, DataError

if TYPE_CHECKING:
    from ..config_schema import RunConfig

VALID_TEMPORAL_METHODS: frozenset[str] = frozenset(
    {
        "bottom_up",
        "top_down",
        "middle_out",
        "ols",
        "wls_struct",
        "struc",
        "wls_var",
        "mint_shrink",
        "mint_nonneg",
        "cross_temporal_mint",
    }
)
TEMPORAL_RECONCILIATION_METHODS = VALID_TEMPORAL_METHODS

DEFAULT_TEMPORAL_FACTORS: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "D": (1, 7, 14, 28),
        "W": (1, 4, 13, 52),
        "M": (1, 3, 6, 12),
        "Q": (1, 2, 4),
        "H": (1, 6, 12, 24),
        "B": (1, 5, 10, 20),
        "Y": (1,),
    }
)


class SafeArrayDict(dict[Any, Any]):
    """Dictionary subclass comparing NumPy array and nested mapping values via `np.array_equal`."""

    def __deepcopy__(self, memo: Any) -> SafeArrayDict:
        copied = SafeArrayDict()
        memo[id(self)] = copied
        for key, value in self.items():
            copied[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        return copied

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, Mapping) or set(self.keys()) != set(other.keys()):
            return False
        for k, v in self.items():
            ov = other[k]
            if isinstance(v, np.ndarray) or isinstance(ov, np.ndarray):
                if not np.array_equal(np.asarray(v), np.asarray(ov)):
                    return False
            elif isinstance(v, Mapping) and isinstance(ov, Mapping):
                if SafeArrayDict(v) != SafeArrayDict(ov):
                    return False
            elif v != ov:
                return False
        return True


_SafeArrayDict: Any = SafeArrayDict


@dataclass(frozen=True)
class TemporalHierarchySpec:
    """Compiled Temporal Hierarchy (`THieF`) aggregation tree over a base horizon.

    Attributes:
        base_freq: Base pandas frequency string (e.g., ``"D"``, ``"W"``, ``"MS"``).
        horizon: Requested base-frequency forecast horizon ``H``.
        padded_horizon: Padded multiple of ``macro_period`` (``P * macro_period >= H``).
        macro_period: Least common multiple ``m`` of all aggregation factors.
        n_macro_periods: Number of complete macro-cycles ``P = ceil(H / m)``.
        aggregations: Ascending tuple of integer aggregation factors starting with ``1``.
        level_names: Coarse-to-fine level identifiers (e.g., ``("k28", "k14", "k7", "k1")``).
        level_slices: Row slice in ``summing_matrix`` for each aggregation factor ``k``.
        summing_matrix: Single-cycle binary summing matrix ``S_temp`` of shape
            ``(n_temp_nodes, macro_period)``, ordered from coarsest factor to ``k=1``.
        full_summing_matrix: Multi-cycle binary summing matrix ``I_P \\otimes S_temp`` of shape
            ``(P * n_temp_nodes, padded_horizon)``.
    """

    base_freq: str
    horizon: int
    padded_horizon: int
    macro_period: int
    n_macro_periods: int
    aggregations: tuple[int, ...]
    level_names: tuple[str, ...]
    level_slices: dict[int, slice]
    summing_matrix: np.ndarray
    full_summing_matrix: np.ndarray

    @property
    def m(self) -> int:
        """Alias for ``macro_period`` (single-cycle base steps)."""
        return self.macro_period

    @property
    def S_temp(self) -> np.ndarray:
        """Alias for ``summing_matrix`` (single-cycle temporal summing matrix)."""
        return self.summing_matrix

    @property
    def factors(self) -> tuple[int, ...]:
        """Alias for ``aggregations`` (ascending temporal factors including ``1``)."""
        return self.aggregations

    @property
    def n_total(self) -> int:
        """Total number of temporal nodes per macro-cycle."""
        return int(self.summing_matrix.shape[0])

    @property
    def n_total_per_cycle(self) -> int:
        """Number of temporal nodes per macro-cycle."""
        return int(self.summing_matrix.shape[0])

    @property
    def n_bottom_per_cycle(self) -> int:
        """Number of base-frequency steps per macro-cycle (``macro_period``)."""
        return int(self.summing_matrix.shape[1])

    @property
    def n_nodes(self) -> int:
        """Total number of temporal nodes across all ``n_macro_periods`` cycles."""
        return int(self.full_summing_matrix.shape[0])

    @property
    def n_bottom(self) -> int:
        """Total number of padded bottom steps across all ``n_macro_periods`` cycles."""
        return int(self.full_summing_matrix.shape[1])

    @property
    def structural_weights(self) -> np.ndarray:
        """Number of base steps summed into each single-cycle temporal node (``S_temp @ 1``)."""
        return self.summing_matrix.sum(axis=1)

    @property
    def full_structural_weights(self) -> np.ndarray:
        """Number of base steps summed into each full-horizon temporal node."""
        return self.full_summing_matrix.sum(axis=1)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TemporalHierarchySpec):
            return False
        return (
            self.base_freq == other.base_freq
            and self.horizon == other.horizon
            and self.padded_horizon == other.padded_horizon
            and self.macro_period == other.macro_period
            and self.n_macro_periods == other.n_macro_periods
            and self.aggregations == other.aggregations
            and self.level_names == other.level_names
            and self.level_slices == other.level_slices
            and np.array_equal(self.summing_matrix, other.summing_matrix)
            and np.array_equal(self.full_summing_matrix, other.full_summing_matrix)
        )


def _normalize_freq_key(freq: str) -> str:
    """Normalize a pandas offset alias into its canonical frequency family."""
    raw = str(freq or "D").strip()
    while raw and raw[0].isdigit():
        raw = raw[1:].strip()
    base = raw.split("-", 1)[0].upper()
    if base in {"D", "B", "C"}:
        return "D"
    if base.startswith("W"):
        return "W"
    if base in {"M", "MS", "ME", "BM", "BMS", "BME"}:
        return "M"
    if base in {"Q", "QS", "QE", "BQ", "BQS", "BQE"}:
        return "Q"
    if base in {"H", "BH"}:
        return "H"
    if base in {"Y", "YS", "YE", "A", "AS", "AE"}:
        return "Y"
    return base or "D"


def default_temporal_aggregations(
    freq: str | int = "D",
    horizon: int | None = None,
    history_len: int | None = None,
    *,
    include_base: bool = False,
) -> list[int]:
    """Return canonical coarse temporal aggregation factors for ``freq`` (pure).

    Standard coarse aggregation ladders:
    * Daily (``"D"`` / ``"B"``): ``[7, 14, 28]``
    * Weekly (``"W"``): ``[4, 13, 52]``
    * Monthly (``"M"`` / ``"MS"`` / ``"ME"``): ``[3, 6, 12]``
    * Quarterly (``"Q"`` / ``"QS"`` / ``"QE"``): ``[2, 4]``
    * Hourly (``"H"`` / ``"h"``): ``[6, 12, 24]``

    When an integer ``m`` is passed as ``freq``, returns all integer divisors ``> 1`` of ``m``
    in ascending order (or including ``1`` when ``include_base=True``).
    When ``history_len`` is provided, filters out any factor ``k`` where ``history_len < 2 * k``
    so every retained coarse level has at least two complete historical blocks.
    """
    if isinstance(freq, (int, np.integer)) and not isinstance(freq, bool):
        m_val = int(freq)
        if m_val < 1:
            raise ConfigError(f"Temporal period m must be >= 1; got {freq}")
        candidates = [k for k in range(2, m_val + 1) if m_val % k == 0]
    else:
        fam = _normalize_freq_key(str(freq))
        if fam == "D":
            candidates = [7, 14, 28]
        elif fam == "W":
            candidates = [4, 13, 52]
        elif fam == "M":
            candidates = [3, 6, 12]
        elif fam == "Q":
            candidates = [2, 4]
        elif fam == "H":
            candidates = [6, 12, 24]
        else:
            target_h = max(2, int(horizon) if horizon is not None and horizon >= 2 else 12)
            candidates = [k for k in range(2, target_h + 1) if target_h % k == 0]
            if not candidates:
                candidates = [2, 4]

    if history_len is not None:
        max_k = max(1, int(history_len) // 2)
        candidates = [k for k in candidates if k <= max_k]

    if include_base:
        return sorted({1, *candidates})
    return sorted(set(candidates))


resolve_temporal_aggregations = default_temporal_aggregations


def build_temporal_summing_matrix(m: int, aggregations: Sequence[int]) -> np.ndarray:
    """Construct the single-cycle binary temporal summing matrix ``S_temp`` of shape
    ``(n_nodes, m)``.
    """
    macro_period = int(m)
    if macro_period < 1:
        raise ConfigError(f"Temporal period m must be >= 1; got {m}")
    agg_tuple = tuple(sorted({1, *(int(k) for k in aggregations if int(k) >= 1)}))
    blocks: list[np.ndarray] = []
    for k in reversed(agg_tuple):
        if macro_period % k != 0:
            raise ConfigError(f"Aggregation factor k={k} must divide macro_period m={macro_period}")
        n_buckets = macro_period // k
        blocks.append(np.kron(np.eye(n_buckets, dtype=float), np.ones((1, k), dtype=float)))
    return np.vstack(blocks) if blocks else np.eye(macro_period, dtype=float)


def build_temporal_hierarchy(
    freq: str | int = "D",
    horizon: int | None = None,
    temporal_aggregations: Sequence[int] | None = None,
    *,
    m: int | None = None,
    aggregations: Sequence[int] | None = None,
    history_len: int | None = None,
) -> TemporalHierarchySpec:
    """Compile a `TemporalHierarchySpec` and summing matrices for ``freq`` and ``horizon``."""
    if m is not None:
        if int(m) < 1:
            raise ConfigError(f"Temporal period m must be >= 1; got {m}")
        eff_m = int(m)
        h = int(horizon) if horizon is not None else eff_m
        freq_key: str | int = eff_m if freq == "D" else freq
    elif isinstance(freq, (int, np.integer)) and not isinstance(freq, bool):
        if int(freq) < 1:
            raise ConfigError(f"Temporal period m must be >= 1; got {freq}")
        eff_m = int(freq)
        h = int(horizon) if horizon is not None else eff_m
        freq_key = eff_m
    else:
        h = int(horizon) if horizon is not None else 14
        freq_key = str(freq)

    if h < 1:
        raise ConfigError(f"horizon must be >= 1 for temporal reconciliation; got {h}")

    explicit = temporal_aggregations if temporal_aggregations is not None else aggregations
    if explicit is not None:
        raw_list = [int(k) for k in explicit]
        if not raw_list:
            raise ConfigError("temporal_aggregations must not be empty when explicitly provided")
        if any(k < 1 for k in raw_list):
            raise ConfigError(
                f"temporal_aggregations factors must be positive integers >= 1; got {raw_list}"
            )
        if len(set(raw_list)) != len(raw_list):
            raise ConfigError(f"temporal_aggregations contains duplicate factors: {raw_list}")
        coarse = [k for k in raw_list if k > 1]
        if history_len is not None:
            max_k = max(1, int(history_len) // 2)
            coarse = [k for k in coarse if k <= max_k]
    else:
        coarse = default_temporal_aggregations(freq_key, horizon=h, history_len=history_len)

    agg_tuple = tuple(sorted({1, *coarse}))
    macro_period = math.lcm(*agg_tuple) if len(agg_tuple) > 1 else 1
    n_macro = max(1, math.ceil(h / macro_period))
    padded_h = n_macro * macro_period

    blocks: list[np.ndarray] = []
    level_names: list[str] = []
    level_slices: dict[int, slice] = {}
    row_cursor = 0

    # Order from coarsest factor k_max down to base k=1 so the bottom macro_period rows are I_m.
    for k in reversed(agg_tuple):
        n_buckets = macro_period // k
        block = np.kron(np.eye(n_buckets, dtype=float), np.ones((1, k), dtype=float))
        blocks.append(block)
        level_names.append(f"k{k}")
        level_slices[int(k)] = slice(row_cursor, row_cursor + n_buckets)
        row_cursor += n_buckets

    s_temp = np.vstack(blocks) if blocks else np.eye(macro_period, dtype=float)
    full_s_temp = np.kron(np.eye(n_macro, dtype=float), s_temp) if n_macro > 1 else s_temp.copy()

    return TemporalHierarchySpec(
        base_freq=str(freq) if not isinstance(freq, (int, np.integer)) else "D",
        horizon=h,
        padded_horizon=padded_h,
        macro_period=macro_period,
        n_macro_periods=n_macro,
        aggregations=agg_tuple,
        level_names=tuple(level_names),
        level_slices=level_slices,
        summing_matrix=s_temp,
        full_summing_matrix=full_s_temp,
    )


build_temporal_hierarchy_spec = build_temporal_hierarchy


def aggregate_temporal_history(
    y: pd.Series | np.ndarray | Sequence[float] | pd.DataFrame,
    k: int,
    *,
    target_col: str = "y",
) -> np.ndarray:
    """Aggregate a 1-D base series into non-overlapping blocks of length ``k`` aligned to the end.

    Drops ``len(y) % k`` oldest observations from the front so the final block ends on the exact
    same cutoff timestamp as the base-frequency series.
    """
    factor = int(k)
    if factor < 1:
        raise ConfigError(f"Temporal aggregation factor k must be >= 1; got {k}")
    if isinstance(y, pd.DataFrame):
        col = target_col if target_col in y.columns else ("yhat" if "yhat" in y.columns else None)
        if col is None:
            raise DataError(f"DataFrame is missing '{target_col}' or 'yhat' column")
        vals = y[col].to_numpy(dtype=float)
    elif isinstance(y, pd.Series):
        vals = y.to_numpy(dtype=float)
    else:
        vals = np.asarray(y, dtype=float).reshape(-1)

    if factor == 1:
        return vals.copy()
    n = len(vals)
    if n < factor:
        return np.empty(0, dtype=float)
    rem = n % factor
    trimmed = vals[rem:] if rem > 0 else vals
    return trimmed.reshape(-1, factor).sum(axis=1)


def aggregate_temporal_series(
    y: pd.Series | np.ndarray | Sequence[float] | pd.DataFrame,
    k: int,
    *,
    date_col: str = "ds",
    target_col: str = "y",
    ts_id_col: str = "ts_id",
) -> np.ndarray | pd.DataFrame:
    """Aggregate a 1-D series (``np.ndarray``) or panel ``DataFrame`` into blocks of ``k``."""
    factor = int(k)
    if factor < 1:
        raise ConfigError(f"Temporal aggregation factor k must be >= 1; got {k}")
    if not isinstance(y, pd.DataFrame):
        return aggregate_temporal_history(y, factor, target_col=target_col)

    df = y.copy()
    if df.empty:
        return df
    dcol = (
        date_col
        if date_col in df.columns
        else ("forecast_date" if "forecast_date" in df.columns else None)
    )
    vcol = target_col if target_col in df.columns else ("yhat" if "yhat" in df.columns else None)
    if vcol is None:
        raise DataError(f"DataFrame must contain '{target_col}' or 'yhat' for temporal aggregation")

    has_id = ts_id_col in df.columns
    groups = df.groupby(ts_id_col, sort=False) if has_id else [(None, df)]
    out_frames: list[pd.DataFrame] = []
    for tid, grp in groups:
        sorted_grp = grp.sort_values(dcol, kind="mergesort") if dcol is not None else grp
        vals = sorted_grp[vcol].to_numpy(dtype=float)
        n = len(vals)
        if n < factor:
            continue
        rem = n % factor
        trimmed_grp = sorted_grp.iloc[rem:] if rem > 0 else sorted_grp
        agg_vals = trimmed_grp[vcol].to_numpy(dtype=float).reshape(-1, factor).sum(axis=1)
        end_rows = trimmed_grp.iloc[factor - 1 :: factor].copy().reset_index(drop=True)
        end_rows[vcol] = agg_vals
        end_rows["temporal_factor"] = factor
        if tid is not None:
            end_rows[ts_id_col] = tid
        out_frames.append(end_rows)

    return pd.concat(out_frames, ignore_index=True) if out_frames else df.iloc[0:0].copy()


def verify_temporal_coherence(
    bottom_yhat: np.ndarray | pd.Series | pd.DataFrame,
    aggregated_by_k: Mapping[Any, np.ndarray] | TemporalHierarchySpec | Sequence[int] | None = None,
    spec: TemporalHierarchySpec | Sequence[int] | None = None,
    *,
    cfg: RunConfig | None = None,
    m: int | None = None,
    aggregations: Sequence[int] | None = None,
    target_col: str = "yhat",
    atol: float = 1e-6,
    raise_on_error: bool = True,
) -> float:
    """Verify exact additive temporal coherence across all complete coarse buckets.

    Supports both:
    * ``verify_temporal_coherence(bottom_yhat_1d, aggregated_by_k_dict, spec=...)``
    * ``verify_temporal_coherence(reconciled_df, ...)`` (using ``df.attrs["aggregated_by_k"]``,
      ``df.attrs["aggregated_by_node_k"]``, or ``df.attrs["aggregated_by_path_node_k"]``).

    Returns the maximum absolute discrepancy across all complete buckets and raises `DataError`
    if it exceeds ``atol`` when ``raise_on_error=True``.
    """
    _ = (cfg, m, aggregations)
    if isinstance(bottom_yhat, pd.DataFrame):
        df = bottom_yhat
        if df.empty:
            return 0.0
        vcol = target_col
        if vcol not in df.columns:
            for cand in ("yhat", "yhat_sample", "y_sample", "y"):
                if cand in df.columns:
                    vcol = cand
                    break
        dcol = None
        for cand in ("forecast_date", "ds", "date"):
            if cand in df.columns:
                dcol = cand
                break

        # Handle multi-path or single-path DataFrame with `aggregated_by_path_node_k`.
        path_agg_map = df.attrs.get("aggregated_by_path_node_k")
        if "path_id" in df.columns and isinstance(path_agg_map, Mapping) and path_agg_map:
            max_p_err = 0.0
            ts_col_p = "ts_id" if "ts_id" in df.columns else None
            indexed_pn: dict[tuple[int, str], dict[int, np.ndarray]] = {}
            for (p_k, n_k, k), arr in path_agg_map.items():
                indexed_pn.setdefault((int(p_k), str(n_k)), {})[int(k)] = arr
            for pid, p_grp in df.groupby("path_id", sort=False):
                pid_int = int(str(pid))
                if ts_col_p is not None:
                    for nid, s_grp in p_grp.groupby(ts_col_p, sort=False):
                        sub_s = s_grp.sort_values(dcol, kind="mergesort") if dcol else s_grp
                        b_v = sub_s[vcol].to_numpy(dtype=float)
                        k_map_p = indexed_pn.get((pid_int, str(nid)))
                        if k_map_p:
                            err = verify_temporal_coherence(
                                b_v,
                                k_map_p,
                                spec=spec,
                                atol=atol,
                                raise_on_error=raise_on_error,
                            )
                            max_p_err = max(max_p_err, err)
            return max_p_err

        if isinstance(aggregated_by_k, Mapping):
            agg_map = aggregated_by_k
        elif df.attrs.get("aggregated_by_node_k"):
            agg_map = df.attrs["aggregated_by_node_k"]
        elif df.attrs.get("aggregated_by_k"):
            agg_map = df.attrs["aggregated_by_k"]
        else:
            # Self-consistency check across aggregated series built from df[vcol].
            factors = (
                list(aggregated_by_k.aggregations)
                if isinstance(aggregated_by_k, TemporalHierarchySpec)
                else (
                    list(aggregated_by_k)
                    if isinstance(aggregated_by_k, Sequence)
                    else (
                        list(spec.aggregations)
                        if isinstance(spec, TemporalHierarchySpec)
                        else (list(spec) if isinstance(spec, Sequence) else [1])
                    )
                )
            )
            grp_cols = [c for c in ("path_id", "model_type", "ts_id") if c in df.columns]
            if grp_cols:
                max_g_err = 0.0
                for _gk, sub_g in df.groupby(grp_cols, sort=False):
                    if dcol is not None:
                        sub_g = sub_g.sort_values(dcol, kind="mergesort")
                    vals = sub_g[vcol].to_numpy(dtype=float)
                    g_map = {int(k): aggregate_temporal_history(vals, int(k)) for k in factors}
                    err = verify_temporal_coherence(
                        vals, g_map, atol=atol, raise_on_error=raise_on_error
                    )
                    max_g_err = max(max_g_err, err)
                return max_g_err
            vals = df[vcol].to_numpy(dtype=float)
            agg_map = {int(k): aggregate_temporal_history(vals, int(k)) for k in factors}
            return verify_temporal_coherence(
                vals, agg_map, atol=atol, raise_on_error=raise_on_error
            )

        sample_key = next(iter(agg_map.keys()), None)
        if isinstance(sample_key, tuple):
            max_err = 0.0
            ts_col = "ts_id" if "ts_id" in df.columns else None
            node_aggs: dict[str, dict[int, np.ndarray]] = {}
            for (nid, k), arr in agg_map.items():
                node_aggs.setdefault(str(nid), {})[int(k)] = np.asarray(arr, dtype=float)
            for nid, k_map in node_aggs.items():
                if ts_col is not None:
                    sub = df[df[ts_col].astype(str) == nid]
                    if "path_id" in sub.columns and sub["path_id"].nunique() > 1:
                        first_pid = sub["path_id"].iloc[0]
                        sub = sub[sub["path_id"] == first_pid]
                    if dcol is not None:
                        sub = sub.sort_values(dcol, kind="mergesort")
                    b_vals = (
                        sub[vcol].to_numpy(dtype=float)
                        if not sub.empty
                        else k_map.get(1, np.empty(0))
                    )
                else:
                    b_vals = df[vcol].to_numpy(dtype=float)
                err = verify_temporal_coherence(
                    b_vals, k_map, spec=spec, atol=atol, raise_on_error=raise_on_error
                )
                max_err = max(max_err, err)
            return max_err

        b_vals = df[vcol].to_numpy(dtype=float)
        return verify_temporal_coherence(
            b_vals, agg_map, spec=spec, atol=atol, raise_on_error=raise_on_error
        )

    b_arr = np.asarray(bottom_yhat, dtype=float).reshape(-1)
    if len(b_arr) == 0 or aggregated_by_k is None or not isinstance(aggregated_by_k, Mapping):
        return 0.0

    max_err = 0.0
    h = len(b_arr)
    for raw_k, coarse_vals in aggregated_by_k.items():
        k = int(raw_k)
        if k <= 1:
            continue
        c_arr = np.asarray(coarse_vals, dtype=float).reshape(-1)
        n_full_buckets = min(h // k, len(c_arr))
        for b_idx in range(n_full_buckets):
            block_sum = float(np.sum(b_arr[b_idx * k : (b_idx + 1) * k]))
            err = abs(block_sum - float(c_arr[b_idx]))
            if raise_on_error and (not np.isfinite(err) or err > atol):
                raise DataError(
                    f"Forecasts are not temporally coherent at factor k={k}, bucket {b_idx} "
                    f"(discrepancy {err:.3e} > {atol:.3e})"
                )
            max_err = max(max_err, err)
    return max_err


normalize_freq_key = _normalize_freq_key
