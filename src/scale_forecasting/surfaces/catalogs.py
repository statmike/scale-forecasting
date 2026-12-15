"""Immutable platform metadata catalogs for AI agent surfaces and MCP (Layer-0 leaf)."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from pydantic import BaseModel

from ..config import (
    BacktestConfig,
    CapacityConfig,
    CapacityServicePolicy,
    ComputeConfig,
    DataConfig,
    EnsembleCompute,
    EnsembleConfig,
    FamilyCompute,
    FeaturesConfig,
    HierarchyConfig,
    HpoConfig,
    OutputConfig,
    ProfileConfig,
    RetryResources,
    RunConfig,
)
from ..errors import EXTRA_MODULES

_SITE_BASE = "https://statmike.github.io/scale-forecasting"
_REPO_URL = "https://github.com/statmike/scale-forecasting"

_MODELS_STATS_MODULES: tuple[str, ...] = ("statsforecast",)
_MODELS_TREES_MODULES: tuple[str, ...] = ("xgboost", "lightgbm", "catboost")
_MODELS_PROPHET_MODULES: tuple[str, ...] = ("prophet",)
_MODELS_DL_MODULES: tuple[str, ...] = ("torch", "neuralprophet", "neuralforecast")
_MODELS_FOUNDATION_MODULES: tuple[str, ...] = ("torch", "chronos", "timesfm")
_MODELS_AUTOML_MODULES: tuple[str, ...] = EXTRA_MODULES["models-automl"]

ALL_EXTRA_MODULES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "gcp": EXTRA_MODULES["gcp"],
        "notebook": EXTRA_MODULES["notebook"],
        "spark": EXTRA_MODULES["spark"],
        "ray": EXTRA_MODULES["ray"],
        "submit": EXTRA_MODULES["submit"],
        "models-stats": _MODELS_STATS_MODULES,
        "models-trees": _MODELS_TREES_MODULES,
        "models-prophet": _MODELS_PROPHET_MODULES,
        "models-dl": _MODELS_DL_MODULES,
        "models-foundation": _MODELS_FOUNDATION_MODULES,
        "models-automl": _MODELS_AUTOML_MODULES,
        "models": (
            *_MODELS_STATS_MODULES,
            *_MODELS_TREES_MODULES,
            *_MODELS_PROPHET_MODULES,
            *_MODELS_DL_MODULES,
            *_MODELS_FOUNDATION_MODULES,
            *_MODELS_AUTOML_MODULES,
        ),
        "all": tuple(
            dict.fromkeys(
                (
                    *EXTRA_MODULES["gcp"],
                    *EXTRA_MODULES["notebook"],
                    *EXTRA_MODULES["spark"],
                    *EXTRA_MODULES["ray"],
                    *_MODELS_STATS_MODULES,
                    *_MODELS_TREES_MODULES,
                    *_MODELS_PROPHET_MODULES,
                    *_MODELS_DL_MODULES,
                    *_MODELS_FOUNDATION_MODULES,
                    *_MODELS_AUTOML_MODULES,
                )
            )
        ),
    }
)

EXTRA_DESCRIPTIONS: Mapping[str, str] = MappingProxyType(
    {
        "gcp": "Google Cloud clients (BigQuery, Storage Read/Write APIs, GCS, Dataproc, Vertex AI)",
        "notebook": "Interactive notebook kernel and matplotlib plotting helpers",
        "spark": "PySpark runtime client plus [gcp]",
        "ray": "Ray cluster/job submission client plus [gcp]",
        "submit": "Alias for [ray] (thin launch-host client for all cloud runtimes)",
        "models-stats": "Nixtla statsforecast statistical models (4 models)",
        "models-trees": "Gradient-boosted tree models: XGBoost, LightGBM, CatBoost (3 models)",
        "models-prophet": "Prophet additive/multiplicative decomposable model (1 model)",
        "models-dl": "PyTorch, NeuralProphet, and NeuralForecast deep-learning models (5 models)",
        "models-foundation": (
            "Open-weight zero-shot foundation models: Chronos-Bolt, Chronos-2, TimesFM (3 models)"
        ),
        "models-automl": "Vertex AI Pipelines / KFP components for Tabular Workflows (4 models)",
        "models": "All 6 model family extras combined",
        "all": "Complete installation (all cloud clients, runtimes, notebooks, and model families)",
    }
)

RUNTIME_CATALOG: tuple[Mapping[str, Any], ...] = (
    MappingProxyType(
        {
            "runtime": "spark",
            "modes": "spark_mode: 'serverless' (default) | 'cluster' (plus interactive Spark "
            "Connect)",
            "families": ("statistical", "ml", "deep_learning"),
            "gpu_types": ("L4 (serverless/cluster)", "T4, A100, A100_80GB (cluster only)"),
            "scaling": "Dynamic executor allocation (max_executors / min_workers / max_workers)",
            "submitter": "scale_forecasting.submit",
            "summary": "Dataproc Serverless batches or ephemeral/existing Dataproc GCE clusters.",
        }
    ),
    MappingProxyType(
        {
            "runtime": "ray",
            "modes": "ray_mode: 'vertex' (default) | 'gke'",
            "families": ("statistical", "ml", "deep_learning"),
            "gpu_types": ("T4", "L4", "A100", "A100_80GB"),
            "scaling": "Autoscaling CPU + GPU worker pools (ray_autoscale, min_workers, "
            "max_workers)",
            "submitter": "scale_forecasting.ray_submit",
            "summary": "Vertex AI Managed Ray or KubeRay on GKE with fractional GPU task packing.",
        }
    ),
    MappingProxyType(
        {
            "runtime": "vertex",
            "modes": "Managed Vertex AI CustomJob worker pool",
            "families": ("statistical", "ml", "deep_learning"),
            "gpu_types": ("T4", "L4", "A100", "A100_80GB"),
            "scaling": "Fixed multi-VM worker pool (workers >= 1, auto-expands for multi-model DL)",
            "submitter": "scale_forecasting.vertex_submit",
            "summary": "Serverless multi-worker Vertex AI CustomJob with BQ Storage Read sharding.",
        }
    ),
    MappingProxyType(
        {
            "runtime": "gce",
            "modes": "Single-VM Container-Optimized OS instance",
            "families": ("statistical", "ml", "deep_learning"),
            "gpu_types": ("T4", "L4", "A100", "A100_80GB"),
            "scaling": "Strictly single-VM (workers = 1) with triple-redundant self-deletion",
            "submitter": "scale_forecasting.gce_submit",
            "summary": "Lowest-overhead single-VM execution with automatic guest + host teardown.",
        }
    ),
    MappingProxyType(
        {
            "runtime": "gke",
            "modes": "gke_mode: 'job' (default, K8s Indexed Job) | 'ray' (KubeRay)",
            "families": ("statistical", "ml", "deep_learning"),
            "gpu_types": ("T4", "L4", "A100", "A100_80GB"),
            "scaling": "Multi-pod Indexed Job (workers >= 1) or autoscaling Ray pods on GKE",
            "submitter": "scale_forecasting.gke_submit",
            "summary": "Runs on an existing or ephemeral Google Kubernetes Engine Standard "
            "cluster.",
        }
    ),
    MappingProxyType(
        {
            "runtime": "vertex_automl",
            "modes": "automl_mode: 'tabular_workflow' (default) | 'training_job'",
            "families": ("automl",),
            "gpu_types": ("T4", "L4", "A100", "A100_80GB"),
            "scaling": "Managed Vertex AI Pipelines / AutoML worker pools (min_workers, "
            "max_workers)",
            "submitter": "scale_forecasting.automl_submit",
            "summary": "Managed global cross-series AutoML (TiDE, TFT, Seq2Seq+, L2L) in Vertex "
            "AI.",
        }
    ),
    MappingProxyType(
        {
            "runtime": "bigquery",
            "modes": "In-warehouse BigQuery ML SQL",
            "families": ("native",),
            "gpu_types": (),
            "scaling": "Managed BigQuery slots (no VM provisioning)",
            "submitter": "scale_forecasting.engines.bigquery_engine",
            "summary": (
                "Zero-copy in-warehouse SQL execution for arima_plus "
                "(ARIMA_PLUS / ARIMA_PLUS_XREG) and timesfm (AI.FORECAST)."
            ),
        }
    ),
)

GPU_CATALOG: tuple[Mapping[str, Any], ...] = (
    MappingProxyType(
        {
            "gpu_type": "T4",
            "vertex_enum": "NVIDIA_TESLA_T4",
            "vram_gib": 16,
            "allowed_counts": (1, 2, 4),
            "auto_machine_type": "n1-standard-8 (1-2 GPUs) | n1-standard-16 (4 GPUs)",
            "compatible_machines": "Any n1-* shape (1-2 GPUs max 48 vCPUs; 4 GPUs up to 96 vCPUs)",
        }
    ),
    MappingProxyType(
        {
            "gpu_type": "L4",
            "vertex_enum": "NVIDIA_L4",
            "vram_gib": 24,
            "allowed_counts": (1, 2, 4, 8),
            "auto_machine_type": "g2-standard-8 (1 GPU) | g2-standard-{24,48,96} (2/4/8 GPUs)",
            "compatible_machines": (
                "1 GPU: g2-standard-{4,8,12,16,32}; 2 GPUs: g2-standard-24; "
                "4 GPUs: g2-standard-48; 8 GPUs: g2-standard-96"
            ),
        }
    ),
    MappingProxyType(
        {
            "gpu_type": "A100",
            "vertex_enum": "NVIDIA_TESLA_A100",
            "vram_gib": 40,
            "allowed_counts": (1, 2, 4, 8, 16),
            "auto_machine_type": "a2-highgpu-{1,2,4,8}g | a2-megagpu-16g",
            "compatible_machines": "Strict 1:1 mapping with accelerator_count",
        }
    ),
    MappingProxyType(
        {
            "gpu_type": "A100_80GB",
            "vertex_enum": "NVIDIA_A100_80GB",
            "vram_gib": 80,
            "allowed_counts": (1, 2, 4, 8),
            "auto_machine_type": "a2-ultragpu-{1,2,4,8}g",
            "compatible_machines": "Strict 1:1 mapping with accelerator_count",
        }
    ),
)

_ENV_VARS_DOC: tuple[tuple[str, bool, str, str], ...] = (
    (
        "SF_PROJECT_ID",
        True,
        "—",
        "Google Cloud project ID hosting BigQuery and compute runtimes.",
    ),
    (
        "SF_CONNECTION",
        True,
        "—",
        "BigLake connection reference (`project.region.connection_name`).",
    ),
    (
        "SF_WAREHOUSE_URI",
        True,
        "—",
        "Cloud Storage warehouse root (`gs://<bucket>/warehouse`).",
    ),
    (
        "SF_DATASET_ID",
        False,
        "scale_forecasting",
        "BigQuery dataset containing source series tables (and registry unless overridden).",
    ),
    (
        "SF_REGISTRY_DATASET_ID",
        False,
        "<SF_DATASET_ID>",
        "Optional separate BigQuery dataset for the 5 registry tables and 11 views.",
    ),
    (
        "SF_REGION",
        False,
        "us-central1",
        "Default Google Cloud region for BigQuery, Dataproc, Vertex AI, and GKE.",
    ),
    (
        "SF_SERVICE_ACCOUNT",
        False,
        "ADC / default SA",
        "Least-privilege runner service account email attached to cloud worker jobs.",
    ),
    (
        "SF_CONTAINER_IMAGE",
        False,
        "Derived from project/region",
        "Artifact Registry container URI for Ray, Vertex CustomJob, GCE, and GKE.",
    ),
    (
        "SF_GKE_CLUSTER",
        False,
        "Ephemeral per-run",
        "Existing GKE cluster name to reuse when `runtime='gke'` or `ray_mode='gke'`.",
    ),
    (
        "SF_SUBNET",
        False,
        "default",
        "VPC subnet name or self-link for private-IP Dataproc, Ray, Vertex, and GCE jobs.",
    ),
    (
        "SF_LOG_LEVEL",
        False,
        "INFO",
        "Root log level for CLI entry points (`DEBUG`, `INFO`, `WARNING`, `ERROR`).",
    ),
)

_CONFIG_MODELS: tuple[tuple[str, str, type[BaseModel]], ...] = (
    ("RunConfig (top-level)", "Root run configuration object.", RunConfig),
    (
        "data (DataConfig)",
        "Source BigQuery table, column names, frequency, and horizon.",
        DataConfig,
    ),
    (
        "features (FeaturesConfig)",
        (
            "Target transforms (including compositional `clr`/`ilr` simplex transforms), "
            "country holidays, covariates (future/past/static), lags, and Fourier terms."
        ),
        FeaturesConfig,
    ),
    (
        "backtest (BacktestConfig)",
        "Expanding, sliding, frozen, or stale cross-validation geometry and decision metric.",
        BacktestConfig,
    ),
    (
        "output (OutputConfig)",
        (
            "Point-forecast arm selection (`raw`, `median`, `mean`, or per-cell `auto`), physical "
            "bounds, Newsvendor underage/overage costs, and online Adaptive Conformal Inference "
            "(`calibration_method`, `aci_gamma`)."
        ),
        OutputConfig,
    ),
    (
        "hpo (HpoConfig)",
        "Optuna hyperparameter optimization (`fleetwide` or `per_series`).",
        HpoConfig,
    ),
    (
        "ensemble (EnsembleConfig)",
        (
            "Calculated (`mean`, `median`, `inverse_error`) and learned (`nnls`, `ridge`, `xgb`) "
            "stackers."
        ),
        EnsembleConfig,
    ),
    (
        "hierarchy (HierarchyConfig)",
        (
            "Cross-sectional aggregation levels, FPP3 reconciliation (`bottom_up`, "
            "`mint_shrink`, ...), temporal hierarchy reconciliation (`THieF`), and cross-temporal "
            "reconciliation (`cross_temporal`, `spatial_temporal_weight`)."
        ),
        HierarchyConfig,
    ),
    (
        "compute (ComputeConfig)",
        (
            "Default runtime, GPU/VM shape, autoscaling bounds, profiling, capacity, and family "
            "overrides."
        ),
        ComputeConfig,
    ),
    (
        "compute.families.<family> (FamilyCompute)",
        (
            "Per-family runtime and hardware override (`statistical`, `ml`, `deep_learning`, "
            "`automl`)."
        ),
        FamilyCompute,
    ),
    (
        "compute.ensemble (EnsembleCompute)",
        "When the ensemble DAG node executes (`barrier` vs. `microbatch`).",
        EnsembleCompute,
    ),
    (
        "compute.profile (ProfileConfig)",
        "Empirical compute profiling (`mode`, `measure`, `source`, safety margins).",
        ProfileConfig,
    ),
    (
        "compute.capacity (CapacityConfig)",
        (
            "Quota preflight and per-service regional capacity retry policies (excluded from "
            "`run_id`)."
        ),
        CapacityConfig,
    ),
    (
        "compute.capacity.<service> (CapacityServicePolicy)",
        "Per-service attempt, wall-clock, pass, and exponential backoff bounds.",
        CapacityServicePolicy,
    ),
    (
        "compute.capacity.retry (RetryResources)",
        "Resource ceiling (`max_executors`) for surgical `--retry` repairs.",
        RetryResources,
    ),
)

_VARIANT_SYNTAX_ROWS: tuple[tuple[str, str], ...] = (
    (
        "`<model>@local` / `<model>@global` / `<model>@hybrid`",
        "Explicitly select per-series local fitting, cross-series global pooling, or hybrid mode.",
    ),
    (
        (
            "`<model>@univariate` / `<model>@cov_none` / `<model>@cov_all` / "
            "`<model>@cov_future_only` / `<model>@cov_past_only` / `<model>@cov_static_only` / "
            "`<model>@cov_dynamic` / `<model>@cov_future_static` / `<model>@cov_past_static`"
        ),
        "Per-model covariate tier ablation override.",
    ),
    (
        "`<model>@direct` / `<model>@recursive`",
        "Select direct multi-horizon step-by-step regressors (`h=1..H`) vs. recursive rollouts.",
    ),
    (
        "`<model>@monotone`",
        (
            "Enforce causal covariate sign constraints (`features.monotonic_constraints`) on "
            "supported learners (`lightgbm`, `xgboost`, `catboost`, `regression_lags`)."
        ),
    ),
    (
        (
            "`<model>@transform_log1p` / `<model>@transform_boxcox` / "
            "`<model>@transform_clr` / `<model>@transform_ilr` / `<model>@transform_none`"
        ),
        (
            "Per-model target transform override (including compositional simplex `transform_clr` "
            "and `transform_ilr` isometric log-ratio transforms)."
        ),
    ),
    (
        (
            "`<model>@cold_start` / `<model>@analog_transfer` / "
            "`<model>@bass_diffusion` / `<model>@weibull_lifecycle` / "
            "`<model>@arps_decline` / `<model>@cold_start_arps`"
        ),
        (
            "Enable cold-start & NPI Empirical-Bayes shrinkage transfer and optionally pin the "
            "launch or depletion archetype (`analog_transfer`, `bass_diffusion`, "
            "`weibull_lifecycle`, or `arps_decline` with analytical `eur_total` / `eur_remaining`)."
        ),
    ),
    (
        "`<model>@aci` / `<model>@aci_norm` / `<model>@aci_normalized`",
        (
            "Per-model online Adaptive Conformal Inference (`aci`) or Locally Adaptive Normalized "
            "CQR (`aci_normalized`) interval calibration override."
        ),
    ),
    (
        "`<model>@similarity_global` / `<model>@similarity_cold_start`",
        (
            "Enable similarity-clustered global pooling (`@similarity_global`, injecting "
            "`__similarity_cluster_id__`) or similarity-driven cold-start donor transfer "
            "(`@similarity_cold_start`, `cold_start_matching = 'similarity'`)."
        ),
    ),
    (
        "`arima_plus_xreg` / `arima_plus@xreg` · `bq_timesfm`",
        (
            "Explicit BigQuery ML `ARIMA_PLUS_XREG` covariate alias (pins `arima_plus` to "
            "univariate `ARIMA_PLUS` when both are listed together; `arima_plus` alone also "
            "upgrades automatically to `ARIMA_PLUS_XREG` when `future_covariates` are configured) "
            "and explicit BigQuery `AI.FORECAST` alias (`bq_timesfm` -> `timesfm`)."
        ),
    ),
)

_NORMALIZATION_RULES: tuple[str, ...] = (
    (
        "1. **HPO requires Backtesting:** `hpo.enabled = true` requires `backtest.enabled = true` "
        "(raises `ConfigError` otherwise)."
    ),
    (
        "2. **Learned Ensembles require Backtesting:** If `ensemble.enabled = true` and "
        "`backtest.enabled = false`, learned strategies (`nnls`, `ridge`, `xgb`) are automatically "
        "dropped with a warning; always set `backtest.enabled = true` when using learned stackers."
    ),
    (
        '3. **Point Forecast Arm (`output.point_forecast`):** Defaults to `"auto"` when '
        '`backtest.enabled = true` and `"median"` when `backtest.enabled = false`. Setting '
        '`"mean"` or `"auto"` when `backtest.enabled = false` raises `ConfigError`.'
    ),
    (
        "4. **Online Adaptive Conformal Inference (`output.calibration_method`):** Supports "
        '`"conformal"`, `"aci"`, and `"aci_normalized"` with step size `output.aci_gamma` '
        "(`0 < aci_gamma <= 0.5`). Post-processing joint copula trajectories "
        "(`Forecaster.sample_trajectories` / `Forecaster.tail_risk_df`) support `copula_type` in "
        '`("auto", "gaussian", "student_t", "iman_conover", "empirical")`.'
    ),
    (
        "5. **Short-Series Backtest Policies (`backtest.short_series`):** `min_folds` cannot "
        'exceed `n_folds`. `short_series = "shrink_train"` requires `min_train_floor` to be set. '
        '`control_arm = true` is forbidden when `scheme = "expanding_stale"`.'
    ),
    (
        "6. **Covariate & Compositional Simplex Hygiene (`features`):** `future_covariates` and "
        "`past_covariates` must be disjoint; `static_covariates` must be disjoint from dynamic "
        "covariates; every key in `exog_lags` and `monotonic_constraints` must name a declared "
        "covariate; `transform` in `('clr', 'ilr')` automatically sets `simplex_sum = 1.0` when "
        "unset."
    ),
    (
        "7. **Hierarchy & Cross-Temporal Hygiene (`hierarchy`):** When `hierarchy.enabled = true`, "
        "both `levels` and `reconciliation_methods` must be non-empty. `hierarchy.cross_temporal = "
        "true` or `'cross_temporal_mint'` in `reconciliation_methods` automatically enables "
        "`reconcile_temporal = true` and validates `spatial_temporal_weight` (`'auto'` or float in "
        "`[0, 1]`)."
    ),
    (
        "8. **Per-Family Runtime & Hardware Constraints (`compute.families`):** Only "
        '`deep_learning` and `automl` families may request `hardware = "gpu"` or `gpu_type`. '
        'Family `automl` must use `runtime = "vertex_automl"`. `runtime = "gce"` is strictly '
        "single-VM (`workers = 1`)."
    ),
    (
        "9. **Time-Series Similarity, Multi-Modal Matching & Merchandising "
        "(`features`, `hierarchy`, `ensemble`):** "
        "`features.cold_start_matching = 'similarity'` uses 7-lens (`hybrid`, "
        "`physics_attractor`, `spectral_phase`, `elastic_dtw`, `minirocket`, "
        "`structural_signature`, `foundation_latent`) and multi-modal (`text_cols`, "
        "`attribute_cols`, `hierarchy_cols`) Day-0 to Day-14 donor matching "
        "(`similarity_method`). "
        "`features.similarity_cluster_feature = true` or `<model>@similarity_global` injects "
        "cluster labels into global models. `hierarchy.similarity_hierarchy = true` "
        "auto-discovers latent cluster hierarchies on flat panels, "
        "`ensemble.similarity_smoothing = true` applies Laplacian graph smoothing across "
        "per-series stacker weights, and `recommend_substitutes_df` / `detect_emerging_trends_df` "
        "provide inventory-aware SKU substitution and emerging trend breakout intelligence."
    ),
    (
        "10. **Cross-Industry Physics/Econometrics & Prescriptive Clearance/Contract MILP "
        "(`features`, `clearance_optimizer`):** "
        "`features.degree_day_cols` synthesizes Heating/Cooling Degree Days (`HDD`/`CDD`), "
        "`features.adstock_rate` applies geometric marketing adstock decay, "
        "`features.supersession_map` chains successor/predecessor SKU histories, and "
        "`<model>@arps_decline` fits hyperbolic/harmonic/exponential production decline curves. "
        "`optimize_clearance_df` and `optimize_contract_volume_df` automatically filter spatial, "
        "temporal (`THieF`), and cross-temporal aggregate nodes (`__agg__`) to prevent "
        "double-counting, partial out exogenous `covariate_cols` via Frisch–Waugh–Lovell (FWL) "
        "with Double-ML `promo_elasticity_df` priority, select per-SKU OOF champion models, "
        "and return bottom-up `hierarchy_rollup_df`. `optimize_assortment_df` solves SKU "
        "retention vs. delisting with similarity-driven demand transference and `walk_rate`; "
        "`optimize_prepacks_df` (`estimate_simplex_size_curves`) solves Aitchison CLR simplex "
        "size-curve and integer pre-pack bundle allocation; and `optimize_rebalancing_df` solves "
        "Hitchcock–Koopmans lateral store-to-store/depot inventory rebalancing."
    ),
)

SITE_BASE = _SITE_BASE
REPO_URL = _REPO_URL
ENV_VARS_DOC = _ENV_VARS_DOC
CONFIG_MODELS = _CONFIG_MODELS
VARIANT_SYNTAX_ROWS = _VARIANT_SYNTAX_ROWS
NORMALIZATION_RULES = _NORMALIZATION_RULES
