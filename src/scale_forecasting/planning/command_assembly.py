"""Per-runtime command assembly, plan emission, and profile source locking."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..errors import ConfigError, get_logger

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..commands import LaunchCommands
    from ..config import RunConfig
    from ..dag import DagNode
    from ..settings import Settings

from .plan_types import (
    LaunchPlan,
)
from .plan_types import (
    RunPlan as _RunPlan,
)

_log = get_logger(__name__)


def _assemble_commands(
    cfg: RunConfig,
    plan: _RunPlan,
    settings: Settings,
    infra: object,
    nodes: Sequence[DagNode],
    *,
    config_uri: str,
    package_uri: str | None,
    launcher_uri: str | None,
) -> dict[str, LaunchCommands]:
    """Build the launch commands for a run, keyed by tier (pure — assembles strings only).

    Always emits ``"main"`` — ``python -m scale_forecasting.main --config-uri …``, the orchestrator
    that reproduces the *full* run (both engines under one run_id). When there are Python-runtime
    models it adds the per-runtime tier: ``"ray"`` (universal only), ``"spark:<family>"`` per
    Serverless family, ``"vertex:<family>"`` per Vertex CustomJob family, ``"gce:<family>"`` per
    Compute Engine single-VM family, and/or ``"gke:<family>"`` per GKE family.
    """
    from ..commands import (
        build_automl_commands,
        build_gce_commands,
        build_gke_commands,
        build_main_command,
        build_ray_commands,
        build_spark_commands,
        build_vertex_commands,
    )

    commands: dict[str, LaunchCommands] = {"main": build_main_command(config_uri)}
    if not plan.python_models:
        return commands
    has_ray = cfg.python_runtime == "ray" or any(n.runtime == "ray" for n in nodes)
    if has_ray:
        commands["ray"] = build_ray_commands(
            config_uri=config_uri, cluster_name=cfg.compute.ray_cluster_name
        )
    if not any(n.runtime in ("spark", "vertex", "vertex_automl", "gce", "gke") for n in nodes):
        return commands

    from ..automl_submit import plan_automl_job
    from ..batch_infra import BatchInfra
    from ..gce_submit import plan_gce_job
    from ..gke_submit import plan_gke_job
    from ..profiling.source import profile_for_run
    from ..registry.ids import (
        dataproc_job_id,
        gce_instance_id,
        gke_job_id,
        vertex_automl_job_id,
        vertex_job_id,
    )
    from ..submit import sizing_properties
    from ..vertex_submit import plan_vertex_job

    if not isinstance(infra, BatchInfra):
        raise ConfigError(
            f"Expected BatchInfra for Spark/Vertex/GCE/GKE runtime, got {type(infra).__name__}"
        )
    profile = None
    if any(n.runtime == "spark" and n.spark_mode != "cluster" for n in nodes):
        profile = profile_for_run(cfg, settings=settings)
    for node in nodes:
        models = list(node.models)
        hardware = node.hardware or "cpu"
        if node.runtime == "spark" and node.spark_mode != "cluster":
            commands[f"spark:{node.family}"] = build_spark_commands(
                settings=settings,
                infra=infra,
                batch_id=dataproc_job_id(node.job_key),
                package_uri=package_uri or "",
                launcher_uri=launcher_uri or "",
                config_uri=config_uri,
                models=models,
                manage_header=True,
                properties=sizing_properties(
                    cfg, models, hardware=hardware, gpu_type=node.gpu_type, profile=profile
                ),
                provisioned_hardware=hardware,
                gpu_type=node.gpu_type,
            )
        elif node.runtime == "vertex":
            fc = cfg.resolve_family_compute(node.family)
            vplan = plan_vertex_job(
                cfg,
                models,
                run_id=plan.run_id,
                job_id=vertex_job_id(node.job_key),
                hardware=hardware,
                gpu_type=node.gpu_type,
                machine_type=fc.machine_type,
                worker_count=fc.workers,
                accelerator_count=fc.accelerator_count or None,
                image_uri=infra.container_image or "",
                package_uri=package_uri or "",
                config_uri=config_uri,
                service_account=infra.compute_sa,
            )
            commands[f"vertex:{node.family}"] = build_vertex_commands(
                config_uri=config_uri,
                package_uri=package_uri,
                settings=settings,
                infra=infra,
                display_name=vplan.display_name,
                models=models,
                job_id=vplan.display_name,
                hardware=vplan.hardware,
                gpu_type=vplan.gpu_type,
                machine_type=vplan.machine_type,
                worker_count=vplan.worker_count,
                accelerator_type=vplan.accelerator_type,
                accelerator_count=vplan.accelerator_count,
            )
        elif node.runtime == "vertex_automl":
            fc = cfg.resolve_family_compute(node.family)
            aplan = plan_automl_job(
                cfg,
                models,
                run_id=plan.run_id,
                job_id=vertex_automl_job_id(node.job_key),
                automl_mode=fc.automl_mode,
                hardware=hardware,
                gpu_type=node.gpu_type,
                machine_type=fc.machine_type,
                max_workers=fc.max_workers or fc.workers,
                accelerator_count=fc.accelerator_count or None,
                config_uri=config_uri,
                service_account=infra.compute_sa,
            )
            commands[f"vertex_automl:{node.family}"] = build_automl_commands(
                config_uri=config_uri,
                job_id=aplan.display_name,
                automl_mode=aplan.automl_mode,
                models=models,
                hardware=aplan.hardware,
                gpu_type=aplan.gpu_type,
                machine_type=aplan.machine_type,
                max_workers=aplan.max_workers,
            )
        elif node.runtime == "gce":
            fc = cfg.resolve_family_compute(node.family)
            gplan = plan_gce_job(
                cfg,
                models,
                run_id=plan.run_id,
                instance_name=gce_instance_id(node.job_key),
                hardware=hardware,
                gpu_type=node.gpu_type,
                machine_type=fc.machine_type,
                accelerator_count=fc.accelerator_count or None,
                image_uri=infra.container_image or "",
                package_uri=package_uri or "",
                config_uri=config_uri,
                service_account=infra.compute_sa,
                subnetwork_uri=infra.subnetwork_uri,
                ttl_seconds=infra.ttl_seconds,
                settings=settings,
                infra=infra,
            )
            commands[f"gce:{node.family}"] = build_gce_commands(
                config_uri=config_uri,
                package_uri=package_uri,
                settings=settings,
                infra=infra,
                instance_name=gplan.instance_name,
                models=models,
                hardware=gplan.hardware,
                gpu_type=gplan.gpu_type,
                machine_type=gplan.machine_type,
            )
        elif node.runtime == "gke":
            fc = cfg.resolve_family_compute(node.family)
            kplan = plan_gke_job(
                cfg,
                models,
                run_id=plan.run_id,
                job_id=gke_job_id(node.job_key),
                gke_mode=fc.gke_mode,
                cluster_name=fc.gke_cluster_name,
                namespace=cfg.compute.gke_namespace,
                hardware=hardware,
                gpu_type=node.gpu_type,
                machine_type=fc.machine_type,
                worker_count=fc.workers,
                accelerator_count=fc.accelerator_count or None,
                image_uri=infra.container_image or "",
                package_uri=package_uri or "",
                config_uri=config_uri,
                service_account=infra.compute_sa,
                subnetwork_uri=infra.subnetwork_uri,
                infra=infra,
            )
            commands[f"gke:{node.family}"] = build_gke_commands(
                config_uri=config_uri,
                package_uri=package_uri,
                settings=settings,
                infra=infra,
                job_id=kplan.job_name,
                gke_mode=kplan.gke_mode,
                cluster_name=None if kplan.ephemeral_cluster else kplan.cluster_name,
                models=models,
                hardware=kplan.hardware,
                gpu_type=kplan.gpu_type,
                machine_type=kplan.machine_type,
                worker_count=kplan.worker_count,
            )
    return commands


def _emit_idempotency(result: LaunchPlan) -> None:
    """Log the exists-vs-new verdict and, when re-running, the ``--force`` guidance.

    A header in `registry.rows.STAGED` gets its own wording. Staging opens a header (see
    `_file_emitted_rows`), so a config that has only ever been staged *does* have a prior header —
    but saying it "already ran" would be false, and the operator's next move is different: the job
    ids from the earlier staging are spent, and re-staging without ``--force`` deliberately reissues
    those same ids so the commands they are already holding stay the right ones.
    """
    from ..registry.rows import STAGED

    idem = result.idempotency
    if not idem.checked:
        return  # registry not consulted (offline / unreachable) — verdict unknown, say nothing
    if not idem.exists:
        _log.info("  new run — this config has not run before")
        return
    if idem.prior_status == STAGED:
        if result.force:
            _log.info(
                "  re-stage (--force): this config was staged but never launched; --force spends a "
                "fresh attempt, so any command emitted earlier names a job id this run no longer "
                "uses"
            )
        else:
            _log.info(
                "  already staged: this config was staged but never launched. Re-staging reissues "
                "the same job ids, so commands emitted earlier stay valid; pass --force to spend a "
                "fresh attempt instead."
            )
        return
    if result.force:
        _log.info(
            "  re-run (--force): this config already ran (%s); it appends to the same run_id "
            "(idempotent, dedupe-on-read)",
            idem.prior_status,
        )
    else:
        _log.warning(
            "  already ran: this config ran before (%s). A re-run is idempotent (dedupe-on-read "
            "under the same run_id); pass --force to acknowledge re-running it.",
            idem.prior_status,
        )


def _emit_plan(result: LaunchPlan) -> None:
    """Log the resolved plan, its DAG nodes, and each launch-command tier (dry-run/stage emit)."""
    verb = "stage" if result.staged else "dry-run"
    _log.info(
        "%s %s: runtime=%s python=%s bq=%s fanout=%s",
        verb,
        result.run_id,
        result.python_runtime,
        result.python_models,
        result.bq_models,
        result.fanout,
    )
    _emit_idempotency(result)
    for node in result.nodes:
        after = f" after [{', '.join(node.depends_on)}]" if node.depends_on else ""
        _log.info("  node %s: %s on %s%s", node.family, node.job_key, node.runtime, after)
    if result.duration_estimate is not None:
        est = result.duration_estimate
        scope_note = (
            f"{est.n_series:,} series"
            if est.n_series_source != "default_100"
            else f"assumed {est.n_series} series; pass --feasibility for live panel"
        )
        _log.info(
            "  estimate (approx, not a quote): p50=%.1fm p90=%.1fm | ~est_cost=$%.2f USD | "
            "bottleneck=%s (%s)",
            est.total_p50_minutes,
            est.total_p90_minutes,
            est.estimated_usd,
            est.bottleneck_family,
            scope_note,
        )
    if result.commands is None:
        _log.info(
            "%s %s: infra unresolved (no SF_* env, or the gcp extra is not installed) — "
            "commands not emitted",
            verb,
            result.run_id,
        )
        return
    for name, lc in result.commands.items():
        _log.info("  [%s] %s", name, lc.universal)
        if lc.native is not None:
            _log.info("  [%s:native] %s", name, lc.native)


def lock_profile_source(cfg: RunConfig, *, settings: Settings | None = None) -> RunConfig:
    """Replace ``compute.profile.source = "auto"`` with the concrete reference it resolves to.

    The lockfile step. Pinning is what makes ``auto`` convenient *and* reproducible: re-running a
    staged config reproduces the original fleet exactly, because what actually resolved is written
    into it rather than re-searched.

    It deliberately does **not** move the ``run_id``. ``registry.ids`` excludes this field from the
    digest, because it is resolved rather than authored — see ``_canonical_config``, which explains
    what went wrong when it was included. Two ``auto`` runs a week apart therefore share an id and
    dedupe on read, while their staged manifests and sizing provenance record the different
    evidence each was sized from. That is the distinction: a run's *identity* is what was asked
    for; its *provenance* is what answered.

    What gets pinned is the **pointer**, never the numbers. The rows behind a ``run_id`` are
    immutable, so the pointer is as good as the values and keeps the config small enough to stay
    readable. When discovery finds nothing, the pin is ``"baseline"`` rather than ``"auto"``: the
    remainder of the chain (shipped baseline, then static) is deterministic, so pinning it makes
    the run reproducible instead of leaving it to re-search later.

    Degrades to the unlocked config when the registry cannot be reached — a plan produced with no
    ``SF_*`` environment is a preview, and it says so elsewhere too (``commands=None``, verdict
    unknown). The run still resolves its source at sizing time; it just is not pinned.
    """
    if not cfg.compute.profile.needs_source_resolution:
        return cfg

    from ..profiling.signature import signature_from_config
    from ..registry.harvest import discover_harvest_run

    want = signature_from_config(cfg)
    try:
        found = discover_harvest_run(
            source_table=want.source_table,
            freq=want.freq,
            target_series=want.n_series,
            target_runtime=cfg.python_runtime,
            settings=settings,
        )
    except Exception as exc:  # noqa: BLE001 - an unpinned plan is a worse plan, not a failed one
        _log.debug("profile source not pinned (registry unreachable): %r", exc)
        return cfg

    locked = found or "baseline"
    _log.info("compute profile source: auto -> %s", locked)
    profile = cfg.compute.profile.model_copy(update={"source": locked})
    return cfg.model_copy(update={"compute": cfg.compute.model_copy(update={"profile": profile})})


assemble_commands = _assemble_commands
emit_idempotency = _emit_idempotency
emit_plan = _emit_plan
