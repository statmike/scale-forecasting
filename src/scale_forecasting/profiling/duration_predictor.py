"""Parametric 7-runtime wall-clock duration and cost predictor."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..config import RunConfig

from .duration_pricing import (
    DurationCalibration,
    DurationEstimate,
    FamilyDurationBreakdown,
)
from .duration_pricing import (
    automl_budget_summary as _automl_budget_summary,
)
from .duration_pricing import (
    estimate_family_cost_and_basis as _estimate_family_cost_and_basis,
)
from .duration_pricing import (
    estimate_parallel_slots as _estimate_parallel_slots,
)
from .duration_pricing import (
    model_single_cell_seconds as _model_single_cell_seconds,
)
from .duration_pricing import (
    resolve_family_machine_and_gpu as _resolve_family_machine_and_gpu,
)
from .duration_pricing import (
    resolve_runtime_mode as _resolve_runtime_mode,
)
from .duration_priors import (
    EMPIRICAL_MODEL_FIT_PRIORS,
    EMPIRICAL_PROVISIONING_PRIORS,
)
from .duration_priors import (
    REF_N_OBS as _REF_N_OBS,
)
from .duration_priors import (
    RUNTIME_EXEC_OVERHEAD_S as _RUNTIME_EXEC_OVERHEAD_S,
)


def predict_run_duration(
    cfg: RunConfig,
    *,
    n_series: int | None = None,
    median_n_obs: float | None = None,
    where: str | None = None,
    borrowed_models: Iterable[str] | None = None,
    calibration: DurationCalibration | None = None,
    bq_dry_run_bytes: int | None = None,
) -> DurationEstimate:
    """Predict wall-clock duration (`p50` / `p90`) and cloud cost (`USD`) for ``cfg`` (pure).

    Args:
        cfg: Validated :class:`~scale_forecasting.config.RunConfig`.
        n_series: Number of time series in the panel (falls back to ``cfg.data.series_limit``
            or ``100`` when unspecified).
        median_n_obs: Median historical observations per series (defaults to ``365.0``).
        where: Optional execution surface override (e.g. ``"local"`` for in-memory DataFrame
            execution where cloud provisioning is ``0.0s``).
        borrowed_models: Optional iterable of model variant names that will be borrowed via
            ``reuse_prior_runs`` instead of re-fitted.
        calibration: Optional custom :class:`DurationCalibration` from
            :func:`calibrate_duration_from_registry`.
        bq_dry_run_bytes: Optional BigQuery dry-run byte count for ``source_table`` to refine
            on-demand SQL scan estimates for ``native`` models.

    Returns:
        :class:`DurationEstimate` with per-family breakdowns, bottleneck family, and cost.
    """
    from ..dag import plan_dag

    if n_series is not None:
        eff_n_series = max(1, int(n_series))
        n_series_source = "measured"
    elif cfg.data.series_limit is not None:
        eff_n_series = max(1, int(cfg.data.series_limit))
        n_series_source = "series_limit"
    else:
        eff_n_series = 100
        n_series_source = "default_100"

    eff_n_obs = max(1.0, float(median_n_obs if median_n_obs is not None else _REF_N_OBS))
    borrowed_set = frozenset(borrowed_models or ())

    prov_priors = (
        calibration.provisioning_priors
        if calibration is not None
        else EMPIRICAL_PROVISIONING_PRIORS
    )
    model_priors = (
        calibration.model_fit_priors if calibration is not None else EMPIRICAL_MODEL_FIT_PRIORS
    )
    basis = calibration.source_dataset if calibration is not None else "reference_5.49M_cells"

    run_dag = plan_dag(cfg)
    family_breakdowns: list[FamilyDurationBreakdown] = []

    for job in run_dag.jobs:
        fam_models = tuple(job.models)
        fam_borrowed = tuple(m for m in fam_models if m in borrowed_set)
        fam_exec = tuple(m for m in fam_models if m not in borrowed_set)

        comp = job.compute
        raw_runtime = job.runtime
        hardware = "cpu" if comp is None else comp.hardware
        eff_runtime, eff_mode = _resolve_runtime_mode(
            cfg,
            raw_runtime,
            None if comp is None else comp.spark_mode,
            None if comp is None else comp.ray_mode,
            None if comp is None else comp.gke_mode,
            None if comp is None else comp.automl_mode,
            where_override=where,
            gke_cluster_name=None if comp is None else comp.gke_cluster_name,
        )

        # If every model in this family is borrowed from a prior run, no cluster is launched!
        if not fam_exec:
            family_breakdowns.append(
                FamilyDurationBreakdown(
                    family=job.family,
                    runtime=eff_runtime,
                    mode="borrowed_reuse",
                    hardware=hardware,
                    models=fam_models,
                    borrowed_models=fam_borrowed,
                    executed_models=(),
                    n_series=eff_n_series,
                    parallel_slots=1,
                    provision_p50_s=0.0,
                    provision_p90_s=0.0,
                    io_s=1.5 if eff_runtime != "local" else 0.05,
                    exec_p50_s=0.0,
                    exec_p90_s=0.0,
                    total_p50_s=1.5 if eff_runtime != "local" else 0.05,
                    total_p90_s=2.5 if eff_runtime != "local" else 0.10,
                    estimated_usd=0.0,
                    pricing_basis="borrowed from prior run ($0 compute)",
                )
            )
            continue

        eff_mt, eff_gpu, eff_acc = _resolve_family_machine_and_gpu(
            cfg, comp, eff_runtime, eff_mode, hardware
        )
        prov_p50, prov_p90 = prov_priors.get(
            (eff_runtime, eff_mode, hardware),
            prov_priors.get((eff_runtime, eff_mode, "cpu"), (60.0, 90.0)),
        )
        slots = _estimate_parallel_slots(
            cfg,
            eff_runtime,
            hardware,
            None if comp is None else comp.workers,
            eff_n_series,
            len(fam_exec),
            machine_type=eff_mt,
            accelerator_count=eff_acc,
        )

        # Storage Read + Write I/O time
        total_rows = eff_n_series * (eff_n_obs + cfg.data.horizon * len(fam_exec))
        io_s = 0.05 + 1.2e-6 * total_rows if eff_runtime == "local" else 2.2 + 8.0e-6 * total_rows

        # Sum execution work across executed models in this family
        per_series_p50 = 0.0
        per_series_p90 = 0.0
        for m in fam_exec:
            m_p50, m_p90 = _model_single_cell_seconds(
                m,
                cfg,
                n_series=eff_n_series,
                median_n_obs=eff_n_obs,
                hardware=hardware,
                gpu_type=eff_gpu,
                model_priors=model_priors,
            )
            per_series_p50 += m_p50
            per_series_p90 += m_p90

        ovh_p50, ovh_p90 = _RUNTIME_EXEC_OVERHEAD_S.get((eff_runtime, eff_mode), (0.0, 0.0))
        exec_p50_s = ovh_p50 + (eff_n_series * per_series_p50) / max(1, slots)
        exec_p90_s = ovh_p90 + (eff_n_series * per_series_p90) / max(1, slots)

        # Scale AutoML wall-clock with train_budget_milli_node_hours / warm-start reuse
        if eff_runtime == "vertex_automl":
            _, avg_nh, _ = _automl_budget_summary(cfg, fam_exec)
            budget_time_mult = max(0.50, avg_nh**0.75)
            exec_p50_s *= budget_time_mult
            exec_p90_s *= budget_time_mult

        # BigQuery SQL models have a query compilation + slot floor (~35s on live BQ)
        if eff_runtime == "bigquery":
            exec_p50_s = max(35.0, exec_p50_s)
            exec_p90_s = max(55.0, exec_p90_s)

        tot_p50 = prov_p50 + io_s + exec_p50_s
        tot_p90 = prov_p90 + io_s * 1.25 + exec_p90_s

        est_usd, pricing_basis = _estimate_family_cost_and_basis(
            cfg,
            comp=comp,
            eff_runtime=eff_runtime,
            eff_mode=eff_mode,
            hardware=hardware,
            fam_exec=fam_exec,
            eff_n_series=eff_n_series,
            eff_n_obs=eff_n_obs,
            slots=slots,
            tot_p50=tot_p50,
            machine_type=eff_mt,
            gpu_type=eff_gpu,
            accelerator_count=eff_acc,
            bq_dry_run_bytes=bq_dry_run_bytes,
        )

        family_breakdowns.append(
            FamilyDurationBreakdown(
                family=job.family,
                runtime=eff_runtime,
                mode=eff_mode,
                hardware=hardware,
                models=fam_models,
                borrowed_models=fam_borrowed,
                executed_models=fam_exec,
                n_series=eff_n_series,
                parallel_slots=slots,
                provision_p50_s=prov_p50,
                provision_p90_s=prov_p90,
                io_s=io_s,
                exec_p50_s=exec_p50_s,
                exec_p90_s=exec_p90_s,
                total_p50_s=tot_p50,
                total_p90_s=tot_p90,
                estimated_usd=est_usd,
                machine_type=eff_mt,
                gpu_type=eff_gpu,
                accelerator_count=eff_acc,
                pricing_basis=pricing_basis,
            )
        )

    if family_breakdowns:
        bottleneck = max(family_breakdowns, key=lambda f: f.total_p50_s)
        base_p50 = bottleneck.total_p50_s
        base_p90 = max(f.total_p90_s for f in family_breakdowns)
        bottleneck_name = bottleneck.family
    else:
        base_p50 = 0.0
        base_p90 = 0.0
        bottleneck_name = "none"

    ensemble_s = 0.0
    if cfg.ensemble.enabled and len(cfg.models) >= 2:
        n_strats = len(cfg.ensemble.strategies)
        if where == "local":
            ensemble_s = 0.08 * n_strats + 0.002 * eff_n_series * n_strats
        else:
            ensemble_s = 3.5 + 0.45 * n_strats + 0.004 * eff_n_series * n_strats

    total_p50_s = base_p50 + ensemble_s
    total_p90_s = base_p90 + ensemble_s * 1.35
    total_usd = sum(f.estimated_usd for f in family_breakdowns)

    return DurationEstimate(
        total_p50_s=total_p50_s,
        total_p90_s=total_p90_s,
        total_p50_minutes=total_p50_s / 60.0,
        total_p90_minutes=total_p90_s / 60.0,
        bottleneck_family=bottleneck_name,
        ensemble_s=ensemble_s,
        estimated_usd=total_usd,
        families=tuple(family_breakdowns),
        basis=basis,
        n_series_source=n_series_source,
    )
