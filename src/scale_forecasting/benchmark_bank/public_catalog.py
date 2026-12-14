"""Catalog of 9 real-world public time-series benchmark specifications."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

import pandas as pd

from .schema import PublicBenchmarkSpec

PUBLIC_BENCHMARK_NAMES: tuple[str, ...] = (
    "m5_walmart",
    "favorita_grocery",
    "m4_daily",
    "m4_weekly",
    "m4_monthly",
    "monash_tourism_monthly",
    "monash_hospital",
    "monash_car_parts",
    "etth1",
)

PUBLIC_BENCHMARK_SPECS: Mapping[str, PublicBenchmarkSpec] = MappingProxyType(
    {
        "m5_walmart": PublicBenchmarkSpec(
            name="m5_walmart",
            title="M5 Forecasting — Accuracy (Walmart Hierarchical Retail Demand)",
            domain="Retail / Hierarchical Intermittent & Smooth SKU Demand",
            freq="D",
            horizon=28,
            default_n_series=24,
            license="M5 Competition Academic & Research Terms (MOFC / Kaggle)",
            citation=(
                "Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). "
                "M5 accuracy competition: Results, findings, and conclusions. "
                "International Journal of Forecasting, 38(4), 1346-1364."
            ),
            homepage_url="https://github.com/Mcompetitions/M5-methods",
            source_urls=(
                "https://huggingface.co/datasets/kashif/M5/resolve/main/calendar.csv",
                "https://huggingface.co/datasets/kashif/M5/resolve/main/sales_train_evaluation.csv",
                "https://huggingface.co/datasets/kashif/M5/resolve/main/sell_prices.csv",
            ),
            future_covariates=("snap_active", "is_event", "sell_price"),
            static_covariates=("cat_id", "dept_id", "store_id", "state_id"),
            hierarchy_id_cols=("state_id", "store_id", "cat_id"),
        ),
        "favorita_grocery": PublicBenchmarkSpec(
            name="favorita_grocery",
            title="Corporación Favorita Store Sales (Promotions, Holidays & Oil Covariates)",
            domain="Grocery Retail / Promotional & Macroeconomic Covariates",
            freq="D",
            horizon=16,
            default_n_series=24,
            license="Competition Research Terms (Corporación Favorita / Kaggle)",
            citation=(
                "Corporación Favorita Grocery Sales Forecasting Benchmark (2018); "
                "adopted in Lim et al. (2021) Temporal Fusion Transformers, Int. J. Forecasting."
            ),
            homepage_url="https://www.kaggle.com/competitions/store-sales-time-series-forecasting",
            source_urls=(
                "https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting/resolve/main/train.csv",
                "https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting/resolve/main/stores.csv",
                "https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting/resolve/main/oil.csv",
                "https://huggingface.co/datasets/t4tiana/store-sales-time-series-forecasting/resolve/main/holidays_events.csv",
            ),
            future_covariates=("onpromotion", "is_holiday"),
            past_covariates=("dcoilwtico",),
            static_covariates=("state", "city", "store_id", "family"),
            hierarchy_id_cols=("state", "store_id"),
        ),
        "m4_daily": PublicBenchmarkSpec(
            name="m4_daily",
            title="M4 Competition — Daily Series (Finance, Macro, Micro & Demographic)",
            domain="Multi-Domain Daily (M4 Competition)",
            freq="D",
            horizon=14,
            default_n_series=24,
            license="CC-BY-4.0 (Mcompetitions)",
            citation=(
                "Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). "
                "The M4 Competition: 100,000 time series and 61 forecasting methods. "
                "International Journal of Forecasting, 36(1), 54-74."
            ),
            homepage_url="https://github.com/Mcompetitions/M4-methods",
            source_urls=(
                "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Daily-train.csv",
                "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Test/Daily-test.csv",
            ),
        ),
        "m4_weekly": PublicBenchmarkSpec(
            name="m4_weekly",
            title="M4 Competition — Weekly Series",
            domain="Multi-Domain Weekly (M4 Competition)",
            freq="W",
            horizon=13,
            default_n_series=24,
            license="CC-BY-4.0 (Mcompetitions)",
            citation=(
                "Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). "
                "The M4 Competition: 100,000 time series and 61 forecasting methods. "
                "International Journal of Forecasting, 36(1), 54-74."
            ),
            homepage_url="https://github.com/Mcompetitions/M4-methods",
            source_urls=(
                "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Weekly-train.csv",
                "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Test/Weekly-test.csv",
            ),
        ),
        "m4_monthly": PublicBenchmarkSpec(
            name="m4_monthly",
            title="M4 Competition — Monthly Series",
            domain="Multi-Domain Monthly (M4 Competition)",
            freq="MS",
            horizon=18,
            default_n_series=24,
            license="CC-BY-4.0 (Mcompetitions)",
            citation=(
                "Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2020). "
                "The M4 Competition: 100,000 time series and 61 forecasting methods. "
                "International Journal of Forecasting, 36(1), 54-74."
            ),
            homepage_url="https://github.com/Mcompetitions/M4-methods",
            source_urls=(
                "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Train/Monthly-train.csv",
                "https://raw.githubusercontent.com/Mcompetitions/M4-methods/master/Dataset/Test/Monthly-test.csv",
            ),
        ),
        "monash_tourism_monthly": PublicBenchmarkSpec(
            name="monash_tourism_monthly",
            title="Monash Archive — Tourism Monthly (Athanasopoulos et al. 2011)",
            domain="Tourism / Strong Multiplicative Seasonality",
            freq="MS",
            horizon=24,
            default_n_series=24,
            license="CC-BY-4.0 (Zenodo / Monash Time Series Forecasting Archive)",
            citation=(
                "Athanasopoulos, G., Hyndman, R. J., Song, H., & Wu, D. C. (2011). "
                "The tourism forecasting competition. Int. J. Forecasting, 27(3), 822-844; "
                "Godahewa et al. (2021) Monash Time Series Forecasting Archive, NeurIPS."
            ),
            homepage_url="https://zenodo.org/records/4656096",
            source_urls=(
                "https://zenodo.org/api/records/4656096/files/tourism_monthly_dataset.zip/content",
            ),
        ),
        "monash_hospital": PublicBenchmarkSpec(
            name="monash_hospital",
            title="Monash Archive — Hospital Patient Counts (Hyndman et al. 2008)",
            domain="Healthcare / Monthly Patient Count Series",
            freq="MS",
            horizon=12,
            default_n_series=24,
            license="CC-BY-4.0 (Zenodo / Monash Time Series Forecasting Archive)",
            citation=(
                "Godahewa, R., Bergmeir, C., Webb, G. I., Hyndman, R. J., & Montero-Manso, P. "
                "(2021). "
                "Monash Time Series Forecasting Archive. NeurIPS Datasets and Benchmarks."
            ),
            homepage_url="https://zenodo.org/records/4656014",
            source_urls=(
                "https://zenodo.org/api/records/4656014/files/hospital_dataset.zip/content",
            ),
        ),
        "monash_car_parts": PublicBenchmarkSpec(
            name="monash_car_parts",
            title="Monash Archive — Car Parts Intermittent Demand (Hyndman & Snyder 2008)",
            domain="Automotive / Sparse Intermittent Spare Parts",
            freq="MS",
            horizon=12,
            default_n_series=24,
            license="CC-BY-4.0 (Zenodo / Monash Time Series Forecasting Archive)",
            citation=(
                "Godahewa, R., Bergmeir, C., Webb, G. I., Hyndman, R. J., & Montero-Manso, P. "
                "(2021). "
                "Monash Time Series Forecasting Archive. NeurIPS Datasets and Benchmarks."
            ),
            homepage_url="https://zenodo.org/records/4656021",
            source_urls=(
                "https://zenodo.org/api/records/4656021/files/car_parts_dataset_without_missing_values.zip/content",
            ),
        ),
        "etth1": PublicBenchmarkSpec(
            name="etth1",
            title="Electricity Transformer Temperature Hourly (ETTh1, Informer Benchmark)",
            domain="Energy / Hourly Transformer Load & Oil Temperature",
            freq="h",
            horizon=24,
            default_n_series=7,
            license="Apache-2.0 (zhouhaoyi/ETDataset)",
            citation=(
                "Zhou, H., Zhang, S., Peng, J., Zhang, S., Li, J., Xiong, H., & Zhang, W. (2021). "
                "Informer: Beyond Efficient Transformer for Long Sequence Time-Series "
                "Forecasting. AAAI."
            ),
            homepage_url="https://github.com/zhouhaoyi/ETDataset",
            source_urls=(
                "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv",
            ),
        ),
    }
)


def list_public_benchmarks() -> list[str]:
    """Return all registered public open-data benchmark names."""
    return list(PUBLIC_BENCHMARK_NAMES)


def public_benchmark_catalog() -> pd.DataFrame:
    """Return a tidy DataFrame summarizing all registered public open-data benchmarks."""
    rows = [spec.to_dict() for spec in PUBLIC_BENCHMARK_SPECS.values()]
    return pd.DataFrame(rows)
