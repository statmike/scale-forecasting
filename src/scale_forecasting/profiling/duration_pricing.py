"""Duration dataclasses, runtime/machine resolution, and per-family cost estimation."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from ..models import base_model_name, get_model

if TYPE_CHECKING:
    from ..config import RunConfig

from ..errors import ModelError, get_logger
from .duration_priors import (
    BQ_ONDEMAND_USD_PER_TIB as _BQ_ONDEMAND_USD_PER_TIB,
)
from .duration_priors import (
    CPU_FAMILY_RATES as _CPU_FAMILY_RATES,
)
from .duration_priors import (
    GPU_CARD_USD_HR as _GPU_CARD_USD_HR,
)
from .duration_priors import (
    GPU_SPEEDUP_BY_TYPE as _GPU_SPEEDUP_BY_TYPE,
)
from .duration_priors import (
    REF_HORIZON as _REF_HORIZON,
)
from .duration_priors import (
    REF_N_OBS as _REF_N_OBS,
)
from .duration_priors import (
    SERVICE_SURCHARGE as _SERVICE_SURCHARGE,
)

_log = get_logger(__name__)


@dataclass(frozen=True)
class DurationCalibration:
    """Calibrated provisioning and per-model execution priors from a BigQuery registry."""

    provisioning_priors: dict[tuple[str, str, str], tuple[float, float]]
    model_fit_priors: dict[str, tuple[float, float]]
    n_runs_analyzed: int
    n_cells_analyzed: int
    source_dataset: str = "reference"

    @property
    def n_jobs_analyzed(self) -> int:
        """Alias for ``n_runs_analyzed``."""
        return self.n_runs_analyzed

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration priors to a JSON-compatible dictionary."""
        return {
            "source_dataset": self.source_dataset,
            "n_runs_analyzed": self.n_runs_analyzed,
            "n_jobs_analyzed": self.n_runs_analyzed,
            "n_cells_analyzed": self.n_cells_analyzed,
            "provisioning_priors": {
                (f"{k[0]}:{k[1]}:{k[2]}" if isinstance(k, tuple) else str(k)): [
                    round(p50, 3),
                    round(p90, 3),
                ]
                for k, (p50, p90) in sorted(
                    self.provisioning_priors.items(), key=lambda kv: str(kv[0])
                )
            },
            "model_fit_priors": {
                k: [round(p50, 4), round(p90, 4)]
                for k, (p50, p90) in sorted(self.model_fit_priors.items())
            },
        }


@dataclass(frozen=True)
class FamilyDurationBreakdown:
    """Estimated wall-clock and cost breakdown for a single model family job."""

    family: str
    runtime: str
    mode: str
    hardware: str
    models: tuple[str, ...]
    borrowed_models: tuple[str, ...]
    executed_models: tuple[str, ...]
    n_series: int
    parallel_slots: int
    provision_p50_s: float
    provision_p90_s: float
    io_s: float
    exec_p50_s: float
    exec_p90_s: float
    total_p50_s: float
    total_p90_s: float
    estimated_usd: float
    machine_type: str | None = None
    gpu_type: str | None = None
    accelerator_count: int = 0
    pricing_basis: str = ""


@dataclass(frozen=True)
class DurationEstimate:
    """Complete parametric wall-clock and cost prediction for a :class:`RunConfig`."""

    total_p50_s: float
    total_p90_s: float
    total_p50_minutes: float
    total_p90_minutes: float
    bottleneck_family: str
    ensemble_s: float
    estimated_usd: float
    families: tuple[FamilyDurationBreakdown, ...]
    basis: str = "reference_5.49M_cells"
    n_series_source: str = "configured"

    @property
    def total_p50_seconds(self) -> float:
        """Alias for ``total_p50_s``."""
        return self.total_p50_s

    @property
    def total_p90_seconds(self) -> float:
        """Alias for ``total_p90_s``."""
        return self.total_p90_s

    @property
    def provision_p50_seconds(self) -> float:
        """Critical-path provisioning P50 duration in seconds."""
        return max((f.provision_p50_s for f in self.families), default=0.0)

    @property
    def execute_p50_seconds(self) -> float:
        """Total model execution P50 duration in seconds across families."""
        return sum((f.exec_p50_s for f in self.families), 0.0)

    @property
    def critical_path_family(self) -> str:
        """Alias for ``bottleneck_family``."""
        return self.bottleneck_family

    @property
    def family_breakdowns(self) -> tuple[FamilyDurationBreakdown, ...]:
        """Alias for ``families``."""
        return self.families

    @property
    def n_series(self) -> int:
        """Series count used for the duration estimate."""
        return self.families[0].n_series if self.families else 0

    def to_dict(self) -> dict[str, Any]:
        """Convert estimate to a JSON-friendly dictionary."""
        fams = [
            {
                **asdict(f),
                "models": list(f.models),
                "borrowed_models": list(f.borrowed_models),
                "executed_models": list(f.executed_models),
            }
            for f in self.families
        ]
        return {
            "n_series": self.n_series,
            "n_series_source": self.n_series_source,
            "total_p50_s": round(self.total_p50_s, 2),
            "total_p90_s": round(self.total_p90_s, 2),
            "total_p50_minutes": round(self.total_p50_minutes, 2),
            "total_p90_minutes": round(self.total_p90_minutes, 2),
            "bottleneck_family": self.bottleneck_family,
            "critical_path_family": self.bottleneck_family,
            "ensemble_s": round(self.ensemble_s, 2),
            "estimated_usd": round(self.estimated_usd, 4),
            "basis": self.basis,
            "families": fams,
            "family_breakdowns": fams,
        }

    def to_dataframe(self) -> pd.DataFrame:
        """Return a per-family breakdown table suitable for notebook display."""
        rows = [
            {
                "family": f.family,
                "runtime": f.runtime,
                "mode": f.mode,
                "hardware": f.hardware,
                "machine_type": f.machine_type or "",
                "gpu_type": f.gpu_type or "",
                "n_models": len(f.models),
                "n_borrowed": len(f.borrowed_models),
                "n_executed": len(f.executed_models),
                "parallel_slots": f.parallel_slots,
                "provision_p50_s": round(f.provision_p50_s, 1),
                "io_s": round(f.io_s, 1),
                "exec_p50_s": round(f.exec_p50_s, 1),
                "total_p50_s": round(f.total_p50_s, 1),
                "total_p90_s": round(f.total_p90_s, 1),
                "estimated_usd": round(f.estimated_usd, 3),
                "pricing_basis": f.pricing_basis,
            }
            for f in self.families
        ]
        return pd.DataFrame(rows)

    def summary(self) -> str:
        """Compact one-line human summary of the predicted wall-clock and cost."""
        return (
            f"p50={self.total_p50_s:.1f}s ({self.total_p50_minutes:.2f}m) | "
            f"p90={self.total_p90_s:.1f}s ({self.total_p90_minutes:.2f}m) | "
            f"bottleneck={self.bottleneck_family} | est_cost=${self.estimated_usd:.2f}"
        )


def _resolve_runtime_mode(
    cfg: RunConfig,
    runtime: str,
    spark_mode: str | None,
    ray_mode: str | None,
    gke_mode: str | None,
    automl_mode: str | None,
    *,
    where_override: str | None = None,
    gke_cluster_name: str | None = None,
) -> tuple[str, str]:
    """Map resolved family compute fields to ``(effective_runtime, effective_mode)``."""
    if where_override == "local":
        return "local", "in_process"
    if runtime == "bigquery":
        return "bigquery", "sql"
    if runtime == "spark":
        sm = spark_mode or "serverless"
        return "spark", sm
    if runtime == "gce":
        return "gce", "single_vm"
    if runtime == "vertex":
        return "vertex", "custom_job"
    if runtime == "gke":
        if gke_mode == "ray":
            return "ray", "gke"
        if gke_cluster_name or cfg.compute.gke_cluster_name:
            return "gke", "job"
        return "gke", "ephemeral_cluster"
    if runtime == "ray":
        if ray_mode == "gke":
            return "ray", "gke"
        if cfg.compute.ray_cluster_name:
            return "ray", "warm_cluster"
        return "ray", "vertex"
    if runtime == "vertex_automl":
        return "vertex_automl", automl_mode or "tabular_workflow"
    return runtime, "in_process"


def _format_bytes(num_bytes: int | float) -> str:
    """Format a byte count compactly for pricing basis notes."""
    val = float(max(0.0, num_bytes))
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if val < 1024.0 or unit == "TiB":
            return f"{val:.0f} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.1f} TiB"


def _vm_hourly_usd(
    machine_type: str,
    *,
    runtime: str,
    hardware: str,
    gpu_type: str | None = None,
    accelerator_count: int = 0,
) -> float:
    """Estimate hourly on-demand USD for a single VM or pod node from its GCE shape and GPUs."""
    from ..resources.catalog import machine_cores, machine_memory_bytes

    cores = max(1, machine_cores(machine_type))
    mem_gib = float(machine_memory_bytes(machine_type)) / float(1024**3)
    family_prefix = machine_type.split("-", 1)[0] if "-" in machine_type else "n2"
    vcpu_rate, gib_rate = _CPU_FAMILY_RATES.get(family_prefix, _CPU_FAMILY_RATES["n2"])
    surcharge = _SERVICE_SURCHARGE.get(runtime, 1.10)
    host_hr = (cores * vcpu_rate + mem_gib * gib_rate) * surcharge
    if hardware == "gpu":
        eff_gpu = gpu_type or "T4"
        n_cards = max(1, accelerator_count or 1)
        gpu_hr = _GPU_CARD_USD_HR.get(eff_gpu, 0.35) * n_cards * surcharge
        return host_hr + gpu_hr
    return host_hr


def _resolve_family_machine_and_gpu(
    cfg: RunConfig,
    comp: Any,
    eff_runtime: str,
    eff_mode: str,
    hardware: str,
) -> tuple[str | None, str | None, int]:
    """Resolve ``(machine_type, gpu_type, accelerator_count)`` for pricing & slot estimation."""
    if eff_runtime in ("local", "bigquery", "vertex_automl"):
        eff_gpu = (comp.gpu_type or cfg.compute.gpu_type) if hardware == "gpu" and comp else None
        eff_acc = (comp.accelerator_count or 1) if hardware == "gpu" and comp else 0
        return None, eff_gpu, eff_acc
    if eff_runtime == "spark" and eff_mode == "serverless":
        return None, ("L4" if hardware == "gpu" else None), (1 if hardware == "gpu" else 0)

    eff_gpu = (
        (comp.gpu_type if comp and comp.gpu_type else cfg.compute.gpu_type)
        if hardware == "gpu"
        else None
    )
    eff_acc = (
        max(
            1,
            (
                comp.accelerator_count
                if comp and comp.accelerator_count
                else cfg.compute.accelerator_count
            ),
        )
        if hardware == "gpu"
        else 0
    )
    comp_mt = None if comp is None else comp.machine_type
    if comp_mt and comp_mt != "auto":
        return comp_mt, eff_gpu, eff_acc
    if cfg.compute.machine_type and cfg.compute.machine_type != "auto":
        return cfg.compute.machine_type, eff_gpu, eff_acc

    if hardware == "gpu":
        if eff_gpu == "L4":
            l4_map = {
                1: "g2-standard-8",
                2: "g2-standard-24",
                4: "g2-standard-48",
                8: "g2-standard-96",
            }
            return l4_map.get(eff_acc, "g2-standard-8"), eff_gpu, eff_acc
        if eff_gpu == "A100":
            a100_map = {
                1: "a2-highgpu-1g",
                2: "a2-highgpu-2g",
                4: "a2-highgpu-4g",
                8: "a2-highgpu-8g",
                16: "a2-megagpu-16g",
            }
            return a100_map.get(eff_acc, "a2-highgpu-1g"), eff_gpu, eff_acc
        if eff_gpu == "A100_80GB":
            a80_map = {
                1: "a2-ultragpu-1g",
                2: "a2-ultragpu-2g",
                4: "a2-ultragpu-4g",
                8: "a2-ultragpu-8g",
            }
            return a80_map.get(eff_acc, "a2-ultragpu-1g"), eff_gpu, eff_acc
        if eff_runtime == "ray":
            return cfg.compute.ray_gpu_machine_type or "n1-standard-8", eff_gpu, eff_acc
        return ("n1-standard-16" if eff_acc == 4 else "n1-standard-8"), eff_gpu, eff_acc

    if eff_runtime == "ray":
        return cfg.compute.ray_cpu_machine_type or "n1-standard-8", None, 0
    if eff_runtime == "spark" and eff_mode == "cluster":
        mfam = cfg.compute.machine_family
        prefix = "n1" if mfam == "auto" else mfam
        return f"{prefix}-standard-8", None, 0
    return "n2-standard-8", None, 0


def _estimate_parallel_slots(
    cfg: RunConfig,
    runtime: str,
    hardware: str,
    workers: int | None,
    n_series: int,
    n_exec_models: int,
    *,
    machine_type: str | None = None,
    accelerator_count: int = 0,
) -> int:
    """Estimate effective concurrent series-cell slots for a family job."""
    from ..resources.catalog import machine_cores

    total_cells = max(1, n_series * max(1, n_exec_models))
    if runtime == "local":
        return min(total_cells, 4)
    if runtime == "bigquery":
        return max(1, min(total_cells, 32))
    cores = machine_cores(machine_type) if machine_type else 8
    gpu_slots = max(2, 2 * max(1, accelerator_count or 1))
    if runtime == "gce":
        per_vm = max(1, cores - 1) if hardware == "cpu" else max(4, gpu_slots)
        return min(total_cells, per_vm)
    if runtime in ("vertex", "gke"):
        w = max(1, workers or cfg.compute.workers or 1)
        slots_per_worker = max(1, cores - 1) if hardware == "cpu" else gpu_slots
        return min(total_cells, w * slots_per_worker)
    if runtime == "spark":
        max_exec = cfg.compute.max_executors or cfg.compute.max_workers or 16
        slots_per_exec = 4 if hardware == "cpu" else 2
        return min(total_cells, max(4, min(max_exec * slots_per_exec, total_cells // 2 + 4)))
    if runtime == "ray":
        max_nodes = cfg.compute.ray_max_nodes or 8
        slots_per_node = max(1, cores - 1) if hardware == "cpu" else gpu_slots
        return min(total_cells, max(4, min(max_nodes * slots_per_node, total_cells // 2 + 4)))
    if runtime == "vertex_automl":
        return max(1, n_series)
    return 4


def _model_single_cell_seconds(
    model_spec: str,
    cfg: RunConfig,
    *,
    n_series: int,
    median_n_obs: float,
    hardware: str,
    gpu_type: str | None = None,
    model_priors: Mapping[str, tuple[float, float]],
) -> tuple[float, float]:
    """Compute `(p50_s, p90_s)` for one `(ts_id, model_spec)` cell including folds and HPO."""
    bname = base_model_name(model_spec)
    base_p50, base_p90 = model_priors.get(bname, (0.50, 0.95))

    # Scale with observation length T and horizon H (sub-linear power law)
    length_factor = max(0.35, min(4.0, (median_n_obs / _REF_N_OBS) ** 0.65))
    horizon_factor = max(0.50, min(3.0, (float(cfg.data.horizon) / _REF_HORIZON) ** 0.40))

    # Covariate width multiplier
    n_covs = len(cfg.features.all_covariates)
    cov_factor = 1.0 + 0.06 * min(10, n_covs)
    if "@univariate" in model_spec or "@cov_none" in model_spec:
        cov_factor = 1.0

    # Direct multi-horizon strategy fits H separate estimators for tree/lag models
    direct_factor = 1.0
    is_direct = (
        "@direct" in model_spec
        or cfg.model_params.get(model_spec, {}).get("strategy") == "direct"
        or cfg.model_params.get(bname, {}).get("strategy") == "direct"
    )
    if is_direct:
        try:
            fam = get_model(bname).family
        except (KeyError, ImportError, ValueError, ModelError) as exc:
            _log.debug("Model family lookup fallback for %s: %s", bname, exc)
            fam = "statistical"
        if fam == "ml" or bname in ("regression_lags", "linear_lags", "ridge_lags"):
            direct_factor = min(6.0, 1.0 + 0.22 * cfg.data.horizon)

    # Fold count and HPO trials
    n_folds = (1 + cfg.backtest.n_folds) if cfg.backtest.enabled else 1
    hpo_mult = 1.0
    if cfg.hpo.enabled and cfg.hpo.n_trials > 0:
        if cfg.hpo.granularity == "per_series":
            hpo_mult = 1.0 + 0.55 * cfg.hpo.n_trials
        else:
            # Fleetwide HPO tunes on a small sample of series before the main fan-out
            sample_frac = min(1.0, float(cfg.hpo.sample_size) / max(1.0, float(n_series)))
            hpo_mult = 1.0 + sample_frac * 0.45 * cfg.hpo.n_trials

    # GPU acceleration speedup for GPU-capable deep learning / foundation models
    hw_factor = 1.0
    if hardware == "gpu":
        try:
            if get_model(bname).gpu_capable:
                hw_factor = _GPU_SPEEDUP_BY_TYPE.get(gpu_type or "T4", 0.38)
        except Exception as exc:  # noqa: BLE001 - ignore unknown model
            import logging

            logging.getLogger(__name__).debug("Model GPU capability lookup skipped: %s", exc)

    mult = (
        length_factor * horizon_factor * cov_factor * direct_factor * n_folds * hpo_mult * hw_factor
    )
    return base_p50 * mult, base_p90 * mult


def _automl_budget_summary(
    cfg: RunConfig,
    fam_exec: tuple[str, ...],
) -> tuple[float, float, bool]:
    """Return ``(total_node_hours, avg_node_hours, any_warm_reuse)`` across AutoML models."""
    total_nh = 0.0
    any_warm = False
    for m in fam_exec:
        bname = base_model_name(m)
        authored = cfg.model_params.get(m) or cfg.model_params.get(bname) or {}
        raw_milli = authored.get("train_budget_milli_node_hours", 1000)
        if isinstance(raw_milli, int | float | str) and not isinstance(raw_milli, bool):
            try:
                milli_val = float(raw_milli)
            except ValueError:
                milli_val = 1000.0
        else:
            milli_val = 1000.0
        nh = max(0.25, milli_val / 1000.0)
        warm = bool(
            authored.get("stage_1_tuning_result_artifact_uri")
            or authored.get("reuse_tuning_from_run_id")
        )
        if warm:
            any_warm = True
            nh *= 0.65
        total_nh += nh
    avg_nh = total_nh / max(1, len(fam_exec))
    return total_nh, avg_nh, any_warm


def _estimate_family_cost_and_basis(
    cfg: RunConfig,
    *,
    comp: Any,
    eff_runtime: str,
    eff_mode: str,
    hardware: str,
    fam_exec: tuple[str, ...],
    eff_n_series: int,
    eff_n_obs: float,
    slots: int,
    tot_p50: float,
    machine_type: str | None,
    gpu_type: str | None,
    accelerator_count: int,
    bq_dry_run_bytes: int | None = None,
) -> tuple[float, str]:
    """Estimate USD cost and human-readable pricing basis for one executed family job."""
    from ..resources.catalog import machine_cores

    if eff_runtime == "local":
        return 0.0, "local in-process ($0 cloud)"

    n_passes = (1 + cfg.backtest.n_folds) if cfg.backtest.enabled else 1

    if eff_runtime == "bigquery":
        if bq_dry_run_bytes is not None and bq_dry_run_bytes >= 0:
            scan_per_pass = float(bq_dry_run_bytes)
            scan_label = f"bq dry-run {_format_bytes(bq_dry_run_bytes)}"
        else:
            n_cols = 3 + len(cfg.features.all_covariates)
            scan_per_pass = float(eff_n_series) * eff_n_obs * float(n_cols) * 24.0
            scan_label = "est. SQL scan"
        total_scan_bytes = scan_per_pass * max(1, len(fam_exec)) * n_passes
        scan_usd = (total_scan_bytes / float(1024**4)) * _BQ_ONDEMAND_USD_PER_TIB
        slot_usd = 0.0
        for m in fam_exec:
            bname = base_model_name(m)
            if "timesfm" in bname or "ai_forecast" in bname:
                slot_usd += 0.012 + 0.000035 * eff_n_series * n_passes
            else:
                slot_usd += 0.008 + 0.000020 * eff_n_series * n_passes
        return scan_usd + slot_usd, f"{scan_label} + BQML"

    if eff_runtime == "vertex_automl":
        total_nh, _, any_warm = _automl_budget_summary(cfg, fam_exec)
        rate_per_nh = 4.80 if hardware == "gpu" else 3.46
        eval_pred_ovh = len(fam_exec) * (0.45 + 0.00002 * eff_n_series * n_passes)
        est_usd = total_nh * rate_per_nh + eval_pred_ovh
        warm_tag = " warm-start" if any_warm else ""
        return est_usd, f"{total_nh:.1f} node-hr AutoML budget{warm_tag}"

    if eff_runtime == "spark" and eff_mode == "serverless":
        node_equiv = max(1.0, float(slots) / (8.0 if hardware == "cpu" else 2.0))
        unit_rate = 0.42 if hardware == "cpu" else 1.35 * max(1, accelerator_count or 1)
        est_usd = (tot_p50 / 3600.0) * unit_rate * node_equiv
        hw_label = "L4 GPU" if hardware == "gpu" else "CPU"
        return est_usd, f"serverless ({hw_label} DCU)"

    if eff_runtime == "spark" and eff_mode == "connect":
        node_equiv = max(1.0, float(slots) / 8.0)
        est_usd = (tot_p50 / 3600.0) * 0.38 * node_equiv
        return est_usd, "spark connect session"

    eff_mt = machine_type or "n2-standard-8"
    worker_hr = _vm_hourly_usd(
        eff_mt,
        runtime=eff_runtime,
        hardware=hardware,
        gpu_type=gpu_type,
        accelerator_count=accelerator_count,
    )
    gpu_tag = f" ({max(1, accelerator_count)}x {gpu_type or 'T4'})" if hardware == "gpu" else ""

    if eff_runtime == "gce":
        return (tot_p50 / 3600.0) * worker_hr, f"1x {eff_mt}{gpu_tag}"

    if eff_runtime == "vertex" or (eff_runtime == "gke" and eff_mode != "ray"):
        n_workers = max(1, (comp.workers if comp and comp.workers else cfg.compute.workers) or 1)
        return (tot_p50 / 3600.0) * worker_hr * n_workers, f"{n_workers}x {eff_mt}{gpu_tag}"

    # Autoscaling pool runtimes: ray (vertex / gke / warm_cluster) and spark cluster
    cores = max(1, machine_cores(eff_mt))
    per_node_slots = (
        max(1, cores - 1) if hardware == "cpu" else max(2, 2 * max(1, accelerator_count or 1))
    )
    n_workers = max(1, math.ceil(float(slots) / float(per_node_slots)))
    head_hr = 0.0
    head_note = ""
    if eff_runtime == "ray" and eff_mode == "vertex":
        head_mt = cfg.compute.ray_head_machine_type or "n1-standard-16"
        head_hr = _vm_hourly_usd(head_mt, runtime="ray", hardware="cpu")
        head_note = f" + {head_mt} head"
    elif (
        eff_runtime == "spark" and eff_mode == "cluster" and not (comp and comp.spark_cluster_name)
    ):
        head_mt = f"{eff_mt.split('-', 1)[0]}-standard-4"
        head_hr = _vm_hourly_usd(head_mt, runtime="spark", hardware="cpu")
        head_note = " + master"

    est_usd = (tot_p50 / 3600.0) * (n_workers * worker_hr + head_hr)
    return est_usd, f"~{n_workers}x {eff_mt}{gpu_tag}{head_note}"


resolve_runtime_mode = _resolve_runtime_mode
format_bytes = _format_bytes
vm_hourly_usd = _vm_hourly_usd
resolve_family_machine_and_gpu = _resolve_family_machine_and_gpu
estimate_parallel_slots = _estimate_parallel_slots
model_single_cell_seconds = _model_single_cell_seconds
automl_budget_summary = _automl_budget_summary
estimate_family_cost_and_basis = _estimate_family_cost_and_basis
