"""Shock specification parser, covariate shock applier, and monotonic clamping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..config import RunConfig
from ..errors import get_logger
from ..monotonicity import infer_shock_sign_from_spec
from ..seasonality import seasonal_period

_log = get_logger(__name__)


def _parse_single_shock(spec: Any) -> list[dict[str, Any]]:
    """Normalize a user shock specification into a list of ``{op, value, start_date, end_date}``."""
    if (
        isinstance(spec, tuple)
        and len(spec) == 2
        and isinstance(spec[0], str)
        and spec[0].strip().lower()
        in ("=", "*", "+", "-", "%", "set", "mul", "multiply", "add", "delta", "pct", "percent")
    ):
        return _parse_single_shock({"op": spec[0], "value": spec[1]})

    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes, Mapping)):
        out: list[dict[str, Any]] = []
        for item in spec:
            out.extend(_parse_single_shock(item))
        return out

    if isinstance(spec, (int, float)) and not isinstance(spec, bool):
        return [{"op": "set", "value": float(spec), "start_date": None, "end_date": None}]

    if isinstance(spec, str):
        s = spec.strip()
        if s.endswith("%"):
            pct = float(s[:-1].strip()) / 100.0
            return [{"op": "mul", "value": 1.0 + pct, "start_date": None, "end_date": None}]
        if s.startswith("*"):
            return [
                {"op": "mul", "value": float(s[1:].strip()), "start_date": None, "end_date": None}
            ]
        if s.startswith("="):
            return [
                {"op": "set", "value": float(s[1:].strip()), "start_date": None, "end_date": None}
            ]
        if s.startswith(("+", "-")):
            return [{"op": "add", "value": float(s), "start_date": None, "end_date": None}]
        return [{"op": "set", "value": float(s), "start_date": None, "end_date": None}]

    if isinstance(spec, Mapping):
        start_d = spec.get("start_date") or spec.get("start")
        end_d = spec.get("end_date") or spec.get("end")
        if "op" in spec:
            op_raw = str(spec["op"]).lower().strip()
            val = float(spec["value"])
            if op_raw in ("mul", "multiply", "*"):
                op = "mul"
            elif op_raw in ("pct", "percent", "%"):
                op = "mul"
                val = 1.0 + (val / 100.0 if abs(val) > 1.0 else val)
            elif op_raw in ("add", "delta", "+"):
                op = "add"
            elif op_raw == "-":
                op = "add"
                val = -val
            elif op_raw in ("set", "override", "="):
                op = "set"
            else:
                raise ValueError(
                    f"Unsupported shock op {op_raw!r}; expected 'mul', 'add', or 'set'"
                )
            return [{"op": op, "value": val, "start_date": start_d, "end_date": end_d}]
        if "factor" in spec:
            return [
                {
                    "op": "mul",
                    "value": float(spec["factor"]),
                    "start_date": start_d,
                    "end_date": end_d,
                }
            ]
        if "pct" in spec:
            pct_v = float(spec["pct"])
            factor = 1.0 + (pct_v / 100.0 if abs(pct_v) > 1.0 else pct_v)
            return [{"op": "mul", "value": factor, "start_date": start_d, "end_date": end_d}]
        if "delta" in spec or "add" in spec:
            dv = float(spec.get("delta", spec.get("add", 0.0)))
            return [{"op": "add", "value": dv, "start_date": start_d, "end_date": end_d}]
        if "set" in spec or "value" in spec:
            sv = float(spec.get("set", spec.get("value", 0.0)))
            return [{"op": "set", "value": sv, "start_date": start_d, "end_date": end_d}]

    raise ValueError(
        f"Invalid scenario shock specification {spec!r}. Use a scalar (1.0), string ('*0.85', "
        "'-15%', '+5', '=1'), or dict ({'op': 'mul', 'value': 0.85, 'start_date': ...})."
    )


def apply_scenario_shocks(
    df: pd.DataFrame,
    shocks: Mapping[str, Any],
    *,
    date_col: str = "ds",
) -> pd.DataFrame:
    """Apply counterfactual covariate shocks to a copy of ``df`` (pure).

    Supports full-horizon or date-windowed perturbations:

    - Multiplicative: ``{"price_index": "*0.85"}``, ``{"price_index": "-15%"}``, or
      ``{"price_index": {"op": "mul", "value": 0.85, "start_date": "2026-03-01",
      "end_date": "2026-03-07"}}``
    - Additive: ``{"temperature": "+5.0"}`` or ``{"temperature": {"op": "add", "value": 5.0}}``
    - Override: ``{"promo": "=1"}``, ``{"promo": 1}``, or ``{"promo": {"op": "set", "value": 1.0}}``
    """
    if df is None or df.empty or not shocks:
        return df.copy() if df is not None else pd.DataFrame()

    out = df.copy()
    eff_date_col = (
        date_col
        if date_col in out.columns
        else (
            "ds"
            if "ds" in out.columns
            else ("forecast_date" if "forecast_date" in out.columns else None)
        )
    )
    dt_series = pd.to_datetime(out[eff_date_col]) if eff_date_col is not None else None

    for col, raw_spec in shocks.items():
        if col not in out.columns:
            out[col] = 0.0
        col_vals = pd.to_numeric(out[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        for rule in _parse_single_shock(raw_spec):
            mask = np.ones(len(out), dtype=bool)
            if dt_series is not None:
                if rule["start_date"] is not None:
                    mask &= (dt_series >= pd.Timestamp(rule["start_date"])).to_numpy(dtype=bool)
                if rule["end_date"] is not None:
                    mask &= (dt_series <= pd.Timestamp(rule["end_date"])).to_numpy(dtype=bool)
            op = rule["op"]
            val = float(rule["value"])
            if op == "mul":
                col_vals[mask] = col_vals[mask] * val
            elif op == "add":
                col_vals[mask] = col_vals[mask] + val
            elif op == "set":
                col_vals[mask] = val
        out[col] = col_vals
    return out


def _build_baseline_future_frame(
    hist_df: pd.DataFrame,
    cfg: RunConfig,
    cov_cols: Sequence[str],
    future_covariates_df: pd.DataFrame | None,
    ts_id: str,
) -> pd.DataFrame:
    """Construct unshocked future covariate DataFrame for ``ts_id`` over ``cfg.data.horizon``."""
    d = cfg.data
    horizon = d.horizon
    last_dt = pd.Timestamp(pd.to_datetime(hist_df[d.date_col]).max())
    future_idx = pd.date_range(start=last_dt, periods=horizon + 1, freq=d.freq)[1:]
    base_df = pd.DataFrame({d.date_col: future_idx, d.ts_id_col: ts_id})

    if future_covariates_df is not None and not future_covariates_df.empty:
        sub_fut = future_covariates_df
        if d.ts_id_col in sub_fut.columns:
            sub_fut = sub_fut[sub_fut[d.ts_id_col].astype(str) == str(ts_id)]
        if not sub_fut.empty:
            f_date_col = (
                d.date_col
                if d.date_col in sub_fut.columns
                else ("ds" if "ds" in sub_fut.columns else None)
            )
            if f_date_col is not None:
                mapped = (
                    sub_fut.assign(_dt=pd.to_datetime(sub_fut[f_date_col]))
                    .drop_duplicates(subset=["_dt"], keep="last")
                    .set_index("_dt")
                )
                for c in cov_cols:
                    if c in mapped.columns:
                        raw_mapped = base_df[d.date_col].map(mapped[c])
                        base_df[c] = pd.to_numeric(raw_mapped, errors="coerce")

    period = max(1, seasonal_period(d.freq))
    for c in cov_cols:
        if c in base_df.columns and base_df[c].notna().all():
            continue
        if c in hist_df.columns:
            hist_vals = (
                pd.to_numeric(hist_df[c], errors="coerce").ffill().bfill().to_numpy(dtype=float)
            )
            if hist_vals.size >= period and period > 1:
                cycle = hist_vals[-period:]
                tiled = np.resize(cycle, horizon)
            elif hist_vals.size > 0:
                tiled = np.full(horizon, float(hist_vals[-1]), dtype=float)
            else:
                tiled = np.zeros(horizon, dtype=float)
        else:
            tiled = np.zeros(horizon, dtype=float)
        if c in base_df.columns:
            existing = pd.to_numeric(base_df[c], errors="coerce").to_numpy(dtype=float)
            base_df[c] = np.where(np.isfinite(existing), existing, tiled)
        else:
            base_df[c] = tiled
    return base_df


def _infer_price_col(
    explicit_price_col: str | None,
    cov_cols: Sequence[str],
    scenarios: Mapping[str, Mapping[str, Any]],
    panel_cols: Sequence[str] = (),
) -> str | None:
    """Resolve ``price_col`` when explicitly provided or when a price column is shocked/present."""
    if explicit_price_col is not None:
        return explicit_price_col
    shocked_cols = {str(k) for shocks in scenarios.values() for k in shocks}
    for cand in ("price", "unit_price", "sell_price", "price_index", "price_idx", "avg_price"):
        if cand in shocked_cols or cand in cov_cols or cand in panel_cols:
            return cand
    return None


def _resolve_unit_cost_array(
    unit_cost: float | Mapping[str, float] | str | None,
    *,
    ts_id: str,
    fut_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    horizon: int,
) -> np.ndarray | None:
    """Resolve per-step unit cost vector of length ``horizon`` for ``ts_id``, or ``None``."""
    if unit_cost is None:
        return None
    if isinstance(unit_cost, (int, float)) and not isinstance(unit_cost, bool):
        return np.full(horizon, float(unit_cost), dtype=float)
    if isinstance(unit_cost, Mapping):
        if str(ts_id) in unit_cost:
            return np.full(horizon, float(unit_cost[str(ts_id)]), dtype=float)
        if unit_cost:
            mean_c = float(np.mean([float(v) for v in unit_cost.values()]))
            return np.full(horizon, mean_c, dtype=float)
        return np.zeros(horizon, dtype=float)
    if isinstance(unit_cost, str):
        if unit_cost in fut_df.columns:
            vals = pd.to_numeric(fut_df[unit_cost], errors="coerce").ffill().bfill().fillna(0.0)
            return vals.to_numpy(dtype=float)[:horizon]
        if unit_cost in hist_df.columns:
            h_vals = pd.to_numeric(hist_df[unit_cost], errors="coerce").dropna()
            last_v = float(h_vals.iloc[-1]) if not h_vals.empty else 0.0
            return np.full(horizon, last_v, dtype=float)
    return None


def _expected_scenario_dir(
    shocks: Mapping[str, Any],
    constraints: Mapping[str, int],
) -> int:
    """Return ``-1`` or ``+1`` when all active constrained shocks agree on direction, else ``0``."""
    if not shocks or not constraints:
        return 0
    dirs: list[int] = []
    for col, spec in shocks.items():
        c_sign = int(constraints.get(str(col), 0))
        sh_sign = infer_shock_sign_from_spec(spec)
        if c_sign != 0 and sh_sign != 0:
            dirs.append(c_sign * sh_sign)
    if dirs and all(d == dirs[0] for d in dirs):
        return int(dirs[0])
    return 0


def _clamp_monotonic_trajectories(
    df: pd.DataFrame,
    scenarios: Mapping[str, Mapping[str, Any]],
    model_mono_map: Mapping[str, dict[str, int]],
    model_native_mono: Mapping[str, bool],
) -> pd.DataFrame:
    """Clamp counterfactual trajectories to respect ``monotonic_constraints`` for models without
    native training-time sign constraints (e.g. ``sarimax@monotone``, ``prophet@monotone``, or
    unconstrained ``ensemble_ridge`` / ``ensemble_xgb`` over all-monotone base models).
    """
    if df.empty:
        return df
    all_base_monotone = bool(model_mono_map) and all(
        any(v != 0 for v in cmap.values()) for cmap in model_mono_map.values()
    )
    merged_base_constraints: dict[str, int] = (
        {k: v for cmap in model_mono_map.values() for k, v in cmap.items() if v != 0}
        if all_base_monotone
        else {}
    )

    base_rows = df[df["scenario"] == "baseline"]
    if base_rows.empty:
        return df
    base_lookup = (
        base_rows.drop_duplicates(subset=["ts_id", "model_type", "ds"])
        .set_index(["ts_id", "model_type", "ds"])["yhat"]
        .to_dict()
    )

    out_records: list[dict[Any, Any]] = []
    for rec in df.to_dict(orient="records"):
        scen = str(rec["scenario"])
        mtype = str(rec["model_type"])
        if scen == "baseline" or scen not in scenarios:
            out_records.append(rec)
            continue

        if mtype.startswith("ensemble_"):
            if not all_base_monotone:
                out_records.append(rec)
                continue
            c_map = merged_base_constraints
        else:
            if model_native_mono.get(mtype, False):
                out_records.append(rec)
                continue
            c_map = model_mono_map.get(mtype, {})
            if not any(v != 0 for v in c_map.values()):
                out_records.append(rec)
                continue

        exp_dir = _expected_scenario_dir(scenarios[scen], c_map)
        if exp_dir == 0:
            out_records.append(rec)
            continue

        key = (str(rec["ts_id"]), mtype, pd.Timestamp(rec["ds"]))
        b_yh = base_lookup.get(key)
        if b_yh is None:
            out_records.append(rec)
            continue

        yh = float(rec["yhat"])
        if (exp_dir == -1 and yh > float(b_yh)) or (exp_dir == 1 and yh < float(b_yh)):
            shift = float(b_yh) - yh
            rec = dict(rec)
            rec["yhat"] = float(b_yh)
            rec["yhat_lower"] = float(rec["yhat_lower"]) + shift
            rec["yhat_upper"] = float(rec["yhat_upper"]) + shift
        out_records.append(rec)

    return pd.DataFrame.from_records(out_records)


def _apply_learned_ensemble_rows(
    base_df: pd.DataFrame,
    wmap: dict[str, float],
    strategy: str,
) -> list[dict[str, Any]]:
    """Blend base scenario predictions by learned stacking weights into ``ensemble_<strategy>``."""
    model_type = f"ensemble_{strategy}"
    rows: list[dict[str, Any]] = []
    if base_df.empty:
        return rows
    models = [m for m in wmap if m in set(base_df["model_type"].unique())]
    if not models:
        return rows
    weights = np.array([wmap[m] for m in models], dtype=float)

    def _blend(value_col: str) -> tuple[pd.Index, np.ndarray]:
        wide = base_df.pivot_table(
            index=["ts_id", "forecast_date"], columns="model_type", values=value_col
        ).reindex(columns=models)
        vals = wide.to_numpy(dtype=float)
        present = ~np.isnan(vals)
        wrow = present * weights
        denom = wrow.sum(axis=1)
        num = np.nansum(np.where(present, vals, 0.0) * weights, axis=1)
        blended = np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), np.nan)
        return wide.index, blended

    index, yhat = _blend("yhat")
    _, lower = _blend("yhat_lower")
    _, upper = _blend("yhat_upper")
    for (ts_id, forecast_date), yh, lo, up in zip(index, yhat, lower, upper, strict=True):
        if np.isnan(yh):
            continue
        rows.append(
            {
                "ts_id": str(ts_id),
                "model_type": model_type,
                "forecast_date": forecast_date,
                "yhat": float(yh),
                "yhat_lower": float(yh) if np.isnan(lo) else float(lo),
                "yhat_upper": float(yh) if np.isnan(up) else float(up),
            }
        )
    return rows


parse_single_shock = _parse_single_shock
build_baseline_future_frame = _build_baseline_future_frame
infer_price_col = _infer_price_col
resolve_unit_cost_array = _resolve_unit_cost_array
expected_scenario_dir = _expected_scenario_dir
clamp_monotonic_trajectories = _clamp_monotonic_trajectories
apply_learned_ensemble_rows = _apply_learned_ensemble_rows
