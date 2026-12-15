"""On-demand public benchmark downloaders and parsers with atomic caching."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..errors import DataError, get_logger, package_version
from .public_catalog import PUBLIC_BENCHMARK_NAMES, PUBLIC_BENCHMARK_SPECS
from .schema import BenchmarkDataset, BenchmarkSpec, PublicBenchmarkSpec

_log = get_logger(__name__)


_MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
_MAX_TSF_UNCOMPRESSED_BYTES = 256 * 1024 * 1024


def _default_cache_root() -> Path:
    """Return a user-owned cache directory (0o700) instead of world-writable /tmp."""
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    root = base / "scale_forecasting" / "public_benchmarks"
    root.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(root, 0o700)
    except OSError:
        _log.debug("Could not chmod benchmark cache directory %s to 0700", root)
    return root


def _user_agent() -> str:
    return f"scale-forecasting/{package_version()}"


def _download_cached_bytes(
    url: str,
    dest: Any,
    *,
    expected_sha256: str | None = None,
    max_bytes: int = _MAX_DOWNLOAD_BYTES,
) -> bytes:
    """Download ``url`` atomically into ``dest`` with size cap and optional SHA-256 check."""
    import hashlib
    import urllib.request

    path = Path(dest)
    if path.is_file() and path.stat().st_size > 0:
        cached = path.read_bytes()
        if expected_sha256 is None or hashlib.sha256(cached).hexdigest() == expected_sha256:
            return cached
        _log.warning("Benchmark cache digest mismatch for %s; re-downloading", path)

    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    chunks: list[bytes] = []
    total = 0
    with urllib.request.urlopen(req, timeout=60) as resp:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise DataError(
                    f"Download from {url!r} exceeded maximum allowed size ({max_bytes} bytes)"
                )
            chunks.append(chunk)
    data = b"".join(chunks)
    if expected_sha256 is not None:
        digest = hashlib.sha256(data).hexdigest()
        if digest != expected_sha256:
            raise DataError(
                f"SHA-256 mismatch for {url!r}: expected {expected_sha256}, got {digest}"
            )
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return data


def _parse_monash_tsf_zip(
    zip_bytes: bytes,
    *,
    pub_spec: PublicBenchmarkSpec,
    n_series: int,
    history_limit: int,
) -> BenchmarkDataset:
    """Parse a Monash `.tsf` zip archive into a :class:`BenchmarkDataset`."""
    import io
    import zipfile

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        tsf_info = next((info for info in zf.infolist() if info.filename.endswith(".tsf")), None)
        if tsf_info is None:
            raise DataError(f"No .tsf member found in Monash archive for {pub_spec.name!r}")
        if tsf_info.file_size > _MAX_TSF_UNCOMPRESSED_BYTES:
            raise DataError(
                f"Monash archive member {tsf_info.filename!r} exceeds size limit "
                f"({tsf_info.file_size} > {_MAX_TSF_UNCOMPRESSED_BYTES} bytes)"
            )
        lines = zf.read(tsf_info).decode("latin-1").splitlines()

    data_idx = next(
        (i for i, line in enumerate(lines) if line.strip().lower().startswith("@data")), None
    )
    if data_idx is None:
        raise DataError(f"Malformed Monash .tsf file for {pub_spec.name!r}: missing @data section")
    hist_frames: list[pd.DataFrame] = []
    oracle_frames: list[pd.DataFrame] = []
    h = pub_spec.horizon
    picked = 0

    for line in lines[data_idx + 1 :]:
        raw = line.strip()
        if not raw or raw.startswith("#"):
            continue
        parts = raw.split(":")
        if len(parts) < 2:
            continue
        ts_id = parts[0].strip()
        start_str = parts[1].strip().split()[0] if len(parts) >= 3 else "2000-01-01"
        vals = [
            float(v)
            for v in parts[-1].split(",")
            if v.strip() and v.strip() != "?" and v.strip().lower() != "nan"
        ]
        if len(vals) < h + 24:
            continue
        vals_arr = np.asarray(vals[-(history_limit + h) :], dtype=np.float64)
        # Skip degenerate all-zero series on car_parts so every sampled series has nonzero demand
        if np.count_nonzero(vals_arr[:-h] > 0) < 4:
            continue
        dates = pd.date_range(start=start_str, periods=len(vals), freq=pub_spec.freq)[
            -(len(vals_arr)) :
        ]
        hist_vals = vals_arr[:-h]
        test_vals = vals_arr[-h:]
        hist_dates = dates[:-h]
        test_dates = dates[-h:]

        hist_frames.append(
            pd.DataFrame({"ts_id": ts_id, "ds": hist_dates, "y": np.round(hist_vals, 4)})
        )
        oracle_frames.append(
            pd.DataFrame(
                {
                    "ts_id": ts_id,
                    "ds": test_dates,
                    "horizon_step": np.arange(1, h + 1, dtype=np.int64),
                    "oracle_yhat": np.round(test_vals, 4),
                    "y_realized": np.round(test_vals, 4),
                }
            )
        )
        picked += 1
        if picked >= n_series:
            break

    if not hist_frames:
        raise DataError(f"No usable series parsed from benchmark {pub_spec.name!r}")
    df = pd.concat(hist_frames, ignore_index=True)
    oracle_df = pd.concat(oracle_frames, ignore_index=True)
    spec = BenchmarkSpec(
        name=pub_spec.name,
        title=pub_spec.title,
        description=f"{pub_spec.citation} ({pub_spec.license})",
        freq=pub_spec.freq,
        horizon=h,
        n_series=picked,
        history_length=int(len(df) // max(1, picked)),
        expected_regime="intermittent" if "car_parts" in pub_spec.name else "smooth",
        non_negative=True,
        integer_valued="car_parts" in pub_spec.name or "hospital" in pub_spec.name,
    )
    return BenchmarkDataset(spec=spec, df=df, future_df=pd.DataFrame(), oracle_future_df=oracle_df)


def fetch_public_benchmark(
    name: str,
    *,
    n_series: int | None = None,
    history_limit: int = 365,
    cache_dir: str | None = None,
) -> BenchmarkDataset:
    """Download and prepare a public real-world benchmark on demand (zero repo data rehosting).

    Fetches official public files into ``cache_dir`` (default
    ``/tmp/scale_forecasting_public_benchmarks/<name>``) and splits each series into historical
    observations (`dataset.df`), future exogenous covariates (`dataset.future_df`), and held-out
    ground-truth test actuals (`dataset.oracle_future_df`).
    """
    import csv
    import io
    import urllib.request
    from pathlib import Path

    if name not in PUBLIC_BENCHMARK_SPECS:
        raise ValueError(
            f"Unknown public benchmark {name!r}; expected one of {PUBLIC_BENCHMARK_NAMES}"
        )
    pub_spec = PUBLIC_BENCHMARK_SPECS[name]
    eff_n = int(n_series or pub_spec.default_n_series)
    h = pub_spec.horizon
    root = (Path(cache_dir) if cache_dir else _default_cache_root()) / name
    root.mkdir(parents=True, exist_ok=True)

    # 1. Monash Archive (.tsf inside .zip on Zenodo)
    if name.startswith("monash_"):
        zip_bytes = _download_cached_bytes(pub_spec.source_urls[0], root / f"{name}.zip")
        return _parse_monash_tsf_zip(
            zip_bytes, pub_spec=pub_spec, n_series=eff_n, history_limit=history_limit
        )

    # 2. ETTh1 (zhouhaoyi/ETDataset on GitHub)
    if name == "etth1":
        csv_bytes = _download_cached_bytes(pub_spec.source_urls[0], root / "ETTh1.csv")
        raw_df = pd.read_csv(io.BytesIO(csv_bytes))
        raw_df["date"] = pd.to_datetime(raw_df["date"])
        raw_df = raw_df.tail(history_limit + h).reset_index(drop=True)
        series_cols = [c for c in raw_df.columns if c != "date"][:eff_n]
        hist_frames: list[pd.DataFrame] = []
        oracle_frames: list[pd.DataFrame] = []
        for col in series_cols:
            vals = pd.to_numeric(raw_df[col], errors="coerce").to_numpy(dtype=np.float64)
            dates = raw_df["date"]
            hist_frames.append(
                pd.DataFrame({"ts_id": col, "ds": dates.iloc[:-h], "y": np.round(vals[:-h], 4)})
            )
            oracle_frames.append(
                pd.DataFrame(
                    {
                        "ts_id": col,
                        "ds": dates.iloc[-h:].to_numpy(),
                        "horizon_step": np.arange(1, h + 1, dtype=np.int64),
                        "oracle_yhat": np.round(vals[-h:], 4),
                        "y_realized": np.round(vals[-h:], 4),
                    }
                )
            )
        df = pd.concat(hist_frames, ignore_index=True)
        oracle_df = pd.concat(oracle_frames, ignore_index=True)
        spec = BenchmarkSpec(
            name=name,
            title=pub_spec.title,
            description=f"{pub_spec.citation} ({pub_spec.license})",
            freq=pub_spec.freq,
            horizon=h,
            n_series=len(series_cols),
            history_length=history_limit,
            expected_regime="erratic",
            non_negative=False,
        )
        return BenchmarkDataset(
            spec=spec, df=df, future_df=pd.DataFrame(), oracle_future_df=oracle_df
        )

    # 3. M4 Competition (Daily, Weekly, Monthly from Mcompetitions/M4-methods)
    if name.startswith("m4_"):
        train_url, test_url = pub_spec.source_urls
        needed_lines = max(eff_n + 5, 105)
        train_cache = root / f"{name}_train_subset_{needed_lines}.csv"
        test_cache = root / f"{name}_test_subset_{needed_lines}.csv"
        if not train_cache.is_file() or not test_cache.is_file():
            for url, out_path in ((train_url, train_cache), (test_url, test_cache)):
                req = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
                with urllib.request.urlopen(req, timeout=60) as resp:
                    lines_collected: list[str] = []
                    for raw_line in resp:
                        lines_collected.append(raw_line.decode("utf-8", errors="ignore"))
                        if len(lines_collected) >= needed_lines:
                            break
                tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
                try:
                    tmp_path.write_text("".join(lines_collected), encoding="utf-8")
                    os.replace(tmp_path, out_path)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)

        hist_frames = []
        oracle_frames = []
        with (
            train_cache.open("r", encoding="utf-8") as f_tr,
            test_cache.open("r", encoding="utf-8") as f_te,
        ):
            r_tr = csv.reader(f_tr)
            r_te = csv.reader(f_te)
            next(r_tr, None)
            next(r_te, None)
            for idx, (row_tr, row_te) in enumerate(zip(r_tr, r_te, strict=False)):
                if idx >= eff_n:
                    break
                ts_id = row_tr[0].strip()
                tr_vals = [float(v) for v in row_tr[1:] if v.strip()]
                te_vals = [float(v) for v in row_te[1 : h + 1] if v.strip()]
                if len(te_vals) < h or len(tr_vals) < 20:
                    continue
                tr_vals = tr_vals[-history_limit:]
                total_len = len(tr_vals) + h
                m4_dates = pd.date_range("2015-01-01", periods=total_len, freq=pub_spec.freq)
                hist_frames.append(
                    pd.DataFrame(
                        {
                            "ts_id": ts_id,
                            "ds": m4_dates[:-h],
                            "y": np.round(np.asarray(tr_vals, dtype=np.float64), 4),
                        }
                    )
                )
                oracle_frames.append(
                    pd.DataFrame(
                        {
                            "ts_id": ts_id,
                            "ds": m4_dates[-h:],
                            "horizon_step": np.arange(1, h + 1, dtype=np.int64),
                            "oracle_yhat": np.round(np.asarray(te_vals, dtype=np.float64), 4),
                            "y_realized": np.round(np.asarray(te_vals, dtype=np.float64), 4),
                        }
                    )
                )
        if not hist_frames:
            raise DataError(f"No usable series parsed from M4 benchmark {name!r}")
        df = pd.concat(hist_frames, ignore_index=True)
        oracle_df = pd.concat(oracle_frames, ignore_index=True)
        spec = BenchmarkSpec(
            name=name,
            title=pub_spec.title,
            description=f"{pub_spec.citation} ({pub_spec.license})",
            freq=pub_spec.freq,
            horizon=h,
            n_series=len(hist_frames),
            history_length=int(len(df) // max(1, len(hist_frames))),
            expected_regime="smooth",
            non_negative=True,
        )
        return BenchmarkDataset(
            spec=spec, df=df, future_df=pd.DataFrame(), oracle_future_df=oracle_df
        )

    # 4. M5 Walmart Hierarchical Retail (calendar + sales_train_evaluation + sell_prices)
    if name == "m5_walmart":
        cal_url, eval_url, price_url = pub_spec.source_urls
        cal_bytes = _download_cached_bytes(cal_url, root / "calendar.csv")
        cal_df = pd.read_csv(io.BytesIO(cal_bytes))
        cal_df["ds"] = pd.to_datetime(cal_df["date"])
        cal_df["is_event"] = cal_df["event_name_1"].notna().astype(np.int64)

        eval_path = root / "sales_train_evaluation.csv"
        if not eval_path.is_file() or eval_path.stat().st_size == 0:
            _download_cached_bytes(eval_url, eval_path)
        price_path = root / "sell_prices.csv"
        if not price_path.is_file() or price_path.stat().st_size == 0:
            _download_cached_bytes(price_url, price_path)

        # Stratified selection across CA_1, CA_2, TX_1, WI_1 and FOODS, HOUSEHOLD, HOBBIES
        sales_df = pd.read_csv(eval_path)
        d_cols = [c for c in sales_df.columns if c.startswith("d_")][-(history_limit + h) :]
        sales_df["_total_vol"] = sales_df[d_cols[-90:]].sum(axis=1)
        active_df = sales_df[sales_df["_total_vol"] >= 30].copy()
        per_group = max(1, math.ceil(eff_n / 6))
        picked_rows = (
            active_df.sort_values("_total_vol", ascending=False)
            .groupby(["state_id", "cat_id"], as_index=False)
            .head(per_group)
            .head(eff_n)
        )
        wanted_pairs = set(zip(picked_rows["store_id"], picked_rows["item_id"], strict=False))

        # Filter sell_prices for selected (store_id, item_id) pairs
        price_chunks: list[pd.DataFrame] = []
        for chunk in pd.read_csv(price_path, chunksize=250_000):
            pair_keys = pd.MultiIndex.from_arrays([chunk["store_id"], chunk["item_id"]])
            mask = pair_keys.isin(wanted_pairs)
            if mask.any():
                price_chunks.append(chunk.loc[mask])
        prices_sub = (
            pd.concat(price_chunks, ignore_index=True)
            if price_chunks
            else pd.DataFrame(columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])
        )

        cal_sub = cal_df[
            ["d", "ds", "wm_yr_wk", "is_event", "snap_CA", "snap_TX", "snap_WI"]
        ].set_index("d")

        hist_frames = []
        fut_frames: list[pd.DataFrame] = []
        oracle_frames = []
        for _, srow in picked_rows.iterrows():
            ts_id = str(srow["id"]).replace("_evaluation", "")
            state_id = str(srow["state_id"])
            store_id = str(srow["store_id"])
            cat_id = str(srow["cat_id"])
            dept_id = str(srow["dept_id"])
            item_id = str(srow["item_id"])
            snap_col = f"snap_{state_id}" if f"snap_{state_id}" in cal_sub.columns else "snap_CA"

            s_cal = cal_sub.loc[d_cols].copy()
            s_cal["y"] = srow[d_cols].to_numpy(dtype=np.float64)
            s_cal["snap_active"] = s_cal[snap_col].to_numpy(dtype=np.int64)
            item_prices = prices_sub[
                (prices_sub["store_id"] == store_id) & (prices_sub["item_id"] == item_id)
            ][["wm_yr_wk", "sell_price"]].drop_duplicates("wm_yr_wk")
            s_cal = s_cal.merge(item_prices, on="wm_yr_wk", how="left")
            # Split before filling so future test prices never leak backward into history.
            hist_prices = s_cal["sell_price"].iloc[:-h].ffill().bfill().fillna(1.0)
            last_hist_price = float(hist_prices.iloc[-1]) if len(hist_prices) > 0 else 1.0
            fut_prices = s_cal["sell_price"].iloc[-h:].ffill().fillna(last_hist_price)
            s_cal["sell_price"] = np.concatenate([hist_prices.to_numpy(), fut_prices.to_numpy()])
            s_cal["ts_id"] = ts_id
            s_cal["state_id"] = state_id
            s_cal["store_id"] = store_id
            s_cal["cat_id"] = cat_id
            s_cal["dept_id"] = dept_id

            cols_keep = [
                "ts_id",
                "ds",
                "y",
                "snap_active",
                "is_event",
                "sell_price",
                "state_id",
                "store_id",
                "cat_id",
                "dept_id",
            ]
            hist_part = s_cal.iloc[:-h][cols_keep].copy()
            test_part = s_cal.iloc[-h:].copy()
            hist_frames.append(hist_part)
            fut_frames.append(
                test_part[["ts_id", "ds", "snap_active", "is_event", "sell_price"]].copy()
            )
            oracle_frames.append(
                pd.DataFrame(
                    {
                        "ts_id": ts_id,
                        "ds": test_part["ds"].to_numpy(),
                        "horizon_step": np.arange(1, h + 1, dtype=np.int64),
                        "oracle_yhat": np.round(test_part["y"].to_numpy(dtype=np.float64), 4),
                        "y_realized": np.round(test_part["y"].to_numpy(dtype=np.float64), 4),
                    }
                )
            )
        if not hist_frames:
            raise DataError(f"No usable series parsed from benchmark {name!r}")
        df = pd.concat(hist_frames, ignore_index=True)
        fut_df = pd.concat(fut_frames, ignore_index=True)
        oracle_df = pd.concat(oracle_frames, ignore_index=True)
        spec = BenchmarkSpec(
            name=name,
            title=pub_spec.title,
            description=f"{pub_spec.citation} ({pub_spec.license})",
            freq=pub_spec.freq,
            horizon=h,
            n_series=len(hist_frames),
            history_length=history_limit,
            expected_regime="smooth",
            non_negative=True,
            integer_valued=True,
            true_covariates=pub_spec.future_covariates,
            static_covariates=pub_spec.static_covariates,
            hierarchy_id_cols=pub_spec.hierarchy_id_cols,
        )
        return BenchmarkDataset(spec=spec, df=df, future_df=fut_df, oracle_future_df=oracle_df)

    # 5. Corporación Favorita Grocery Sales (train + stores + oil + holidays_events)
    train_url, stores_url, oil_url, hol_url = pub_spec.source_urls
    stores_df = pd.read_csv(io.BytesIO(_download_cached_bytes(stores_url, root / "stores.csv")))
    oil_df = pd.read_csv(io.BytesIO(_download_cached_bytes(oil_url, root / "oil.csv")))
    hol_df = pd.read_csv(io.BytesIO(_download_cached_bytes(hol_url, root / "holidays_events.csv")))

    train_path = root / "train.csv"
    if not train_path.is_file() or train_path.stat().st_size == 0:
        _download_cached_bytes(train_url, train_path)

    target_stores = [1, 2, 3, 44, 45, 47, 48, 49]
    target_families = [
        "GROCERY I",
        "BEVERAGES",
        "PRODUCE",
        "CLEANING",
        "DAIRY",
        "BREAD/BAKERY",
    ]
    sub_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        train_path,
        usecols=["date", "store_nbr", "family", "sales", "onpromotion"],
        chunksize=500_000,
    ):
        m = (
            chunk["store_nbr"].isin(target_stores)
            & chunk["family"].isin(target_families)
            & (chunk["date"] >= "2016-06-01")
        )
        if m.any():
            sub_chunks.append(chunk.loc[m])
    if not sub_chunks:
        raise DataError(f"No matching rows found in Favorita dataset for {name!r}")
    raw_fav = pd.concat(sub_chunks, ignore_index=True)
    raw_fav["ds"] = pd.to_datetime(raw_fav["date"])
    oil_df["ds"] = pd.to_datetime(oil_df["date"])
    oil_sub = oil_df[["ds", "dcoilwtico"]].drop_duplicates("ds").sort_values("ds")
    # Forward-fill chronologically on the daily calendar without cross-series leakage.
    oil_sub["dcoilwtico"] = oil_sub["dcoilwtico"].ffill().fillna(45.0)

    hol_df["ds"] = pd.to_datetime(hol_df["date"])
    nat_hols = set(
        hol_df.loc[hol_df["transferred"].fillna(False) == False, "ds"].unique()  # noqa: E712
    )

    raw_fav = raw_fav.merge(stores_df[["store_nbr", "city", "state"]], on="store_nbr", how="left")
    raw_fav = raw_fav.merge(oil_sub, on="ds", how="left")
    raw_fav["is_holiday"] = raw_fav["ds"].isin(nat_hols).astype(np.int64)
    raw_fav["store_id"] = "store_" + raw_fav["store_nbr"].astype(str)
    raw_fav["ts_id"] = (
        raw_fav["store_id"] + "__" + raw_fav["family"].str.replace(" ", "_").str.replace("/", "_")
    )

    unique_ids = sorted(raw_fav["ts_id"].unique())[:eff_n]
    raw_fav = raw_fav[raw_fav["ts_id"].isin(unique_ids)].sort_values(["ts_id", "ds"])
    raw_fav["dcoilwtico"] = raw_fav.groupby("ts_id", sort=False)["dcoilwtico"].ffill().fillna(45.0)

    hist_frames = []
    fut_frames = []
    oracle_frames = []
    for raw_tid, grp in raw_fav.groupby("ts_id", sort=False):
        ts_id = str(raw_tid)
        g = grp.tail(history_limit + h).copy()
        if len(g) < h + 30:
            continue
        g["y"] = np.round(pd.to_numeric(g["sales"], errors="coerce").fillna(0.0).to_numpy(), 4)
        g["onpromotion"] = pd.to_numeric(g["onpromotion"], errors="coerce").fillna(0.0).to_numpy()
        cols_keep = [
            "ts_id",
            "ds",
            "y",
            "onpromotion",
            "is_holiday",
            "dcoilwtico",
            "state",
            "city",
            "store_id",
            "family",
        ]
        hist_part = g.iloc[:-h][cols_keep].copy()
        test_part = g.iloc[-h:].copy()
        hist_frames.append(hist_part)
        fut_frames.append(test_part[["ts_id", "ds", "onpromotion", "is_holiday"]].copy())
        oracle_frames.append(
            pd.DataFrame(
                {
                    "ts_id": str(ts_id),
                    "ds": test_part["ds"].to_numpy(),
                    "horizon_step": np.arange(1, h + 1, dtype=np.int64),
                    "oracle_yhat": np.round(test_part["y"].to_numpy(dtype=np.float64), 4),
                    "y_realized": np.round(test_part["y"].to_numpy(dtype=np.float64), 4),
                }
            )
        )

    if not hist_frames:
        raise DataError(f"No usable series parsed from Favorita benchmark {name!r}")
    df = pd.concat(hist_frames, ignore_index=True)
    fut_df = pd.concat(fut_frames, ignore_index=True)
    oracle_df = pd.concat(oracle_frames, ignore_index=True)
    spec = BenchmarkSpec(
        name=name,
        title=pub_spec.title,
        description=f"{pub_spec.citation} ({pub_spec.license})",
        freq=pub_spec.freq,
        horizon=h,
        n_series=len(hist_frames),
        history_length=int(len(df) // max(1, len(hist_frames))),
        expected_regime="smooth",
        non_negative=True,
        true_covariates=pub_spec.future_covariates,
        static_covariates=pub_spec.static_covariates,
        hierarchy_id_cols=pub_spec.hierarchy_id_cols,
    )
    return BenchmarkDataset(spec=spec, df=df, future_df=fut_df, oracle_future_df=oracle_df)


parse_monash_tsf_zip = _parse_monash_tsf_zip
