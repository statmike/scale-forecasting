"""Immutable empirical provisioning, per-model fit, and cloud pricing priors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass

from types import MappingProxyType

_REF_N_OBS = 365.0
_REF_HORIZON = 28.0

# Empirical provisioning priors (p50_seconds, p90_seconds) keyed by (runtime, mode, hardware).
# Calibrated from 661 completed jobs across all 7 runtimes in the reference BigQuery registry.
EMPIRICAL_PROVISIONING_PRIORS: Mapping[tuple[str, str, str], tuple[float, float]] = (
    MappingProxyType(
        {
            ("local", "in_process", "cpu"): (0.0, 0.0),
            ("local", "in_process", "gpu"): (0.0, 0.0),
            ("bigquery", "sql", "cpu"): (13.1, 74.7),
            ("spark", "serverless", "cpu"): (64.4, 67.0),
            ("spark", "serverless", "gpu"): (78.0, 96.0),
            ("spark", "cluster", "cpu"): (145.0, 185.0),
            ("spark", "cluster", "gpu"): (415.8, 812.8),
            ("spark", "connect", "cpu"): (2.0, 5.0),
            ("gce", "single_vm", "cpu"): (239.5, 242.7),
            ("gce", "single_vm", "gpu"): (116.6, 238.0),
            ("vertex", "custom_job", "cpu"): (142.5, 409.6),
            ("vertex", "custom_job", "gpu"): (196.4, 249.1),
            ("gke", "job", "cpu"): (79.8, 425.0),
            ("gke", "job", "gpu"): (227.3, 418.0),
            ("gke", "ephemeral_cluster", "cpu"): (380.0, 440.0),
            ("gke", "ephemeral_cluster", "gpu"): (418.0, 480.0),
            ("ray", "vertex", "cpu"): (221.3, 790.4),
            ("ray", "vertex", "gpu"): (404.1, 880.0),
            ("ray", "warm_cluster", "cpu"): (12.0, 25.0),
            ("ray", "warm_cluster", "gpu"): (15.0, 30.0),
            ("ray", "gke", "cpu"): (22.0, 48.0),
            ("ray", "gke", "gpu"): (35.0, 75.0),
            ("vertex_automl", "tabular_workflow", "cpu"): (1930.0, 3600.0),
            ("vertex_automl", "tabular_workflow", "gpu"): (1930.0, 3600.0),
            ("vertex_automl", "training_job", "cpu"): (1930.0, 3600.0),
            ("vertex_automl", "training_job", "gpu"): (1930.0, 3600.0),
        }
    )
)

# Fixed distributed worker bootstrap, connector initialization & Write-API commit overhead
# (p50_s, p90_s) observed inside execute_seconds on cloud jobs (even for 10-series smoke runs).
_RUNTIME_EXEC_OVERHEAD_S: Mapping[tuple[str, str], tuple[float, float]] = MappingProxyType(
    {
        ("local", "in_process"): (0.0, 0.0),
        ("bigquery", "sql"): (28.0, 45.0),
        ("spark", "serverless"): (165.0, 225.0),
        ("spark", "cluster"): (35.0, 60.0),
        ("spark", "connect"): (8.0, 15.0),
        ("gce", "single_vm"): (45.0, 75.0),
        ("vertex", "custom_job"): (45.0, 75.0),
        ("gke", "job"): (38.0, 65.0),
        ("gke", "ephemeral_cluster"): (45.0, 75.0),
        ("ray", "vertex"): (85.0, 140.0),
        ("ray", "warm_cluster"): (18.0, 32.0),
        ("ray", "gke"): (25.0, 45.0),
        ("vertex_automl", "tabular_workflow"): (1800.0, 3200.0),
        ("vertex_automl", "training_job"): (1800.0, 3200.0),
    }
)

# Per-model single-fit wall seconds (p50_s, p90_s) normalized to a single fold at T=365, H=28.
# Global/panel models (scope="global") record per-series amortized fit seconds across a panel.
EMPIRICAL_MODEL_FIT_PRIORS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        # Statistical family (18 models)
        "naive_mean": (0.018, 0.035),
        "naive_last": (0.018, 0.035),
        "naive_drift": (0.020, 0.038),
        "naive_seasonal": (0.028, 0.052),
        "naive_moving_average": (0.022, 0.042),
        "snaive": (0.028, 0.052),
        "croston": (0.065, 0.120),
        "fft": (0.038, 0.075),
        "regression_lags": (0.042, 0.085),
        "holtwinters": (0.120, 0.240),
        "theta": (0.140, 0.260),
        "stl_bagging": (0.330, 0.580),
        "sarimax": (0.620, 1.150),
        "prophet": (0.420, 0.780),
        "autoets": (1.050, 1.950),
        "auto_ces": (1.120, 2.100),
        "ucm": (1.650, 3.100),
        "kalman": (4.200, 7.800),
        "auto_arima": (7.500, 14.500),
        "tbats": (8.100, 15.800),
        "auto_theta": (9.800, 18.500),
        # ML family (5 models)
        "lightgbm": (0.380, 0.680),
        "xgboost": (0.280, 0.520),
        "catboost": (1.250, 2.200),
        "random_forest": (2.600, 4.500),
        "linear_lags": (0.038, 0.072),
        # Deep Learning & Foundation family (8 models)
        "chronos_bolt": (0.240, 0.450),
        "chronos2": (0.950, 1.800),
        "timesfm_torch": (1.850, 3.200),
        "tide": (0.220, 0.420),
        "tsmixer": (0.240, 0.460),
        "patchtst": (0.350, 0.680),
        "tft": (0.920, 1.750),
        "neuralprophet": (18.500, 32.000),
        # Vertex AI AutoML family (4 models — amortized per series in cloud workflow)
        "vertex_l2l": (12.000, 22.000),
        "vertex_automl": (12.000, 22.000),
        "vertex_AutoML": (12.000, 22.000),
        "vertex_seq2seq": (8.500, 15.000),
        "vertex_tft": (10.500, 18.000),
        "vertex_tide": (9.500, 16.500),
        # BigQuery ML Native family (2 models — SQL query execution amortized per series)
        "arima_plus": (0.085, 0.160),
        "timesfm": (0.065, 0.120),
        "bqml_arima_plus": (0.085, 0.160),
        "bqml_timesfm": (0.065, 0.120),
    }
)


# Approximate us-central1 on-demand (vcpu_usd_hr, gib_usd_hr) rates by GCE machine family
_CPU_FAMILY_RATES: Mapping[str, tuple[float, float]] = MappingProxyType(
    {
        "e2": (0.0218, 0.0029),
        "n1": (0.0316, 0.0042),
        "n2d": (0.0337, 0.0045),
        "n2": (0.0388, 0.0052),
        "c2": (0.0418, 0.0056),
        "g2": (0.0310, 0.0041),
        "a2": (0.0316, 0.0042),
    }
)

# Managed service compute multiplier over raw GCE VM shapes
_SERVICE_SURCHARGE: Mapping[str, float] = MappingProxyType(
    {
        "gce": 1.00,
        "gke": 1.05,
        "spark": 1.12,
        "vertex": 1.14,
        "ray": 1.15,
    }
)

# Approximate us-central1 on-demand accelerator hourly rates per attached GPU card
_GPU_CARD_USD_HR: Mapping[str, float] = MappingProxyType(
    {
        "T4": 0.35,
        "L4": 0.70,
        "A100": 2.93,
        "A100_80GB": 3.93,
    }
)

# Per-card throughput multiplier (< 1.0 = faster) for GPU-capable models
_GPU_SPEEDUP_BY_TYPE: Mapping[str, float] = MappingProxyType(
    {
        "T4": 0.42,
        "L4": 0.35,
        "A100": 0.22,
        "A100_80GB": 0.20,
    }
)

# Standard BigQuery on-demand analysis rate ($6.25 per TiB scanned)
_BQ_ONDEMAND_USD_PER_TIB = 6.25


_DEFAULT_MODE_BY_RUNTIME: Mapping[str, str] = MappingProxyType(
    {
        "spark": "serverless",
        "vertex": "custom_job",
        "gce": "single_vm",
        "ray": "vertex",
        "bigquery": "sql",
        "vertex_automl": "tabular_workflow",
        "local": "in_process",
        "gke": "job",
    }
)

REF_N_OBS = _REF_N_OBS
REF_HORIZON = _REF_HORIZON
RUNTIME_EXEC_OVERHEAD_S = _RUNTIME_EXEC_OVERHEAD_S
CPU_FAMILY_RATES = _CPU_FAMILY_RATES
SERVICE_SURCHARGE = _SERVICE_SURCHARGE
GPU_CARD_USD_HR = _GPU_CARD_USD_HR
GPU_SPEEDUP_BY_TYPE = _GPU_SPEEDUP_BY_TYPE
BQ_ONDEMAND_USD_PER_TIB = _BQ_ONDEMAND_USD_PER_TIB
DEFAULT_MODE_BY_RUNTIME = _DEFAULT_MODE_BY_RUNTIME
