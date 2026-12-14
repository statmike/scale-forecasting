"""Pure local environment and cloud-readiness probe for AI agents and MCP."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from ..benchmarks import list_benchmarks
from ..errors import is_importable, package_version
from ..models import get_model, list_models
from ..policy.constants import EXPOSURE_TIERS, SCALE_REGIMES
from .catalogs import ALL_EXTRA_MODULES, ENV_VARS_DOC

logger = logging.getLogger(__name__)


def default_repo_root() -> Path:
    """Return the repository root directory relative to the installed package."""
    return Path(__file__).resolve().parents[3]


def adc_present() -> bool:
    """Check whether Application Default Credentials appear configured offline."""
    env_creds = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()
    if env_creds and Path(env_creds).is_file():
        return True
    gcloud_config_dir = os.environ.get("CLOUDSDK_CONFIG", "").strip()
    if gcloud_config_dir:
        custom_adc = Path(gcloud_config_dir) / "application_default_credentials.json"
        if custom_adc.is_file():
            return True
    try:
        gcloud_adc = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
        if gcloud_adc.is_file():
            return True
    except RuntimeError as exc:
        logger.debug("HOME directory unavailable during ADC probe: %s", exc)
    return bool(
        os.environ.get("GCE_METADATA_HOST")
        or os.environ.get("K_SERVICE")
        or os.environ.get("CLOUD_RUN_JOB")
    )


def probe_environment(repo_root: Path | None = None) -> dict[str, Any]:
    """Inspect active Python environment, extras, models, and GCP readiness.

    Performs zero network calls and imports no cloud libraries, so it is safe to
    invoke in a bare ``pip install scale-forecasting`` install.
    """
    root = repo_root or default_repo_root()
    extras_status: dict[str, dict[str, Any]] = {}
    for extra_name, modules in ALL_EXTRA_MODULES.items():
        missing_mods = [mod for mod in modules if not is_importable(mod)]
        extras_status[extra_name] = {
            "installed": len(missing_mods) == 0,
            "missing_modules": missing_mods,
            "install_command": f'pip install "scale-forecasting[{extra_name}]"',
        }

    available_models_list: list[str] = []
    missing_models_list: list[dict[str, str]] = []
    for name in list_models():
        cls = get_model(name)
        extra_needed = cls.optional_extra or ("gcp" if cls.runtime == "bigquery" else "core")
        if cls.is_available():
            available_models_list.append(name)
        else:
            missing_models_list.append(
                {
                    "model": name,
                    "family": cls.family,
                    "runtime": cls.runtime,
                    "package": cls.package,
                    "extra": extra_needed,
                    "install_command": f'pip install "scale-forecasting[{extra_needed}]"',
                }
            )

    env_vars: dict[str, dict[str, Any]] = {}
    for var_name, required, default_val, _desc in ENV_VARS_DOC:
        raw = os.environ.get(var_name, "").strip()
        env_vars[var_name] = {
            "set": bool(raw),
            "required_for_cloud": required,
            "default": default_val,
            "value": raw if raw else None,
        }

    required_cloud_vars = ("SF_PROJECT_ID", "SF_CONNECTION", "SF_WAREHOUSE_URI")
    missing_cloud_vars = [key for key in required_cloud_vars if not env_vars[key]["set"]]
    settings_configured = len(missing_cloud_vars) == 0
    dotenv_present = (Path.cwd() / ".env.infra").is_file() or (root / ".env.infra").is_file()
    adc_ok = adc_present()
    gcp_installed = bool(extras_status["gcp"]["installed"])

    cloud_ready = gcp_installed and settings_configured and adc_ok
    recommendations: list[str] = []
    if not gcp_installed:
        recommendations.append(
            "Install Google Cloud clients for BigQuery/Vertex/Dataproc: "
            'pip install "scale-forecasting[gcp]"'
        )
    if missing_cloud_vars:
        if dotenv_present:
            recommendations.append(
                f"Load infrastructure environment variables "
                f"({', '.join(missing_cloud_vars)} missing): "
                "set -a && source .env.infra && set +a"
            )
        else:
            recommendations.append(
                f"Export required cloud environment variables: {', '.join(missing_cloud_vars)}"
            )
    if gcp_installed and not adc_ok:
        recommendations.append(
            "Configure Application Default Credentials for cloud execution: "
            "gcloud auth application-default login"
        )
    if missing_models_list:
        recommendations.append(
            f"{len(missing_models_list)} optional model(s) not installed locally; install all "
            'with: pip install "scale-forecasting[models]" (or pass --ignore-unavailable-models)'
        )

    return {
        "python_version": sys.version.split()[0],
        "package_version": package_version(),
        "extras": extras_status,
        "models": {
            "total": len(list_models()),
            "available_count": len(available_models_list),
            "available": available_models_list,
            "monotonic_models": list_models(supports_monotonic_constraints=True),
            "missing": missing_models_list,
        },
        "settings_env": {
            "configured": settings_configured,
            "missing_required": missing_cloud_vars,
            "dotenv_infra_present": dotenv_present,
            "variables": env_vars,
        },
        "adc_configured": adc_ok,
        "execution_paths_ready": {
            "path_1_offline_playground_and_dry_run": True,
            "path_2_cloud_plan_feasibility_and_stage": cloud_ready,
            "path_3_cloud_multi_family_dag_run": cloud_ready,
            "path_4_direct_family_submitters": cloud_ready,
            "path_5_airflow_dag_emission": True,
        },
        "auto_forecaster": {
            "exposure_tiers": list(EXPOSURE_TIERS.keys()),
            "scale_regimes": list(SCALE_REGIMES.keys()),
            "where_options": ["auto", "local", "bigquery", "cloud_cpu", "cloud_all"],
            "optimization_goals": ["accuracy", "probabilistic", "service_level", "fast"],
            "benchmarks_count": len(list_benchmarks()),
            "practitioner_questions_count": 7,
            "calibration_methods": ["conformal", "aci", "aci_normalized"],
            "cold_start_archetypes": [
                "auto",
                "analog_transfer",
                "bass_diffusion",
                "weibull_lifecycle",
                "arps_decline",
            ],
            "similarity_methods": [
                "hybrid",
                "physics_attractor",
                "spectral_phase",
                "elastic_dtw",
                "minirocket",
                "structural_signature",
                "foundation_latent",
            ],
            "evolve_targets": [
                "features",
                "ensemble",
                "model",
                "policy",
                "similarity_kernel",
            ],
            "workbench_capabilities": [
                "promo_elasticity",
                "scenarios",
                "goal_seek",
                "temporal_reconciliation",
                "simplex",
                "cold_start",
                "aci_cqr_calibration",
                "trajectory_copula",
                "inventory_optimizer",
                "scenario_optimizer",
                "time_series_similarity",
                "sku_substitutes",
                "emerging_trends",
                "clearance_optimizer",
                "contract_volume_optimizer",
                "assortment_optimizer",
                "prepack_optimizer",
                "rebalancing_optimizer",
            ],
        },
        "recommended_actions": recommendations,
    }
