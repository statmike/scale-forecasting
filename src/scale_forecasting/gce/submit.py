"""GCE single-VM launcher with zone failover, triple-redundant teardown, and CLI."""

from __future__ import annotations

import argparse
import time
from typing import TYPE_CHECKING, Any

from .. import capacity, staging
from ..batch_infra import BatchInfra
from ..commands import build_driver_args
from ..compute_fallback import Candidate
from ..config import RunConfig
from ..engines.ray_io import pool_families
from ..errors import ConfigError, EngineError, configure_cli_logging, get_logger, require_extra
from ..job_outcome import launch_window_start
from ..probes.vocabulary import ProbeHandle
from ..profiling.source import profile_for_run
from ..quota.demands import preflight_gce
from ..quota.reconcile import QuotaPreflight
from ..registry.header import merge_header_telemetry, sizing_telemetry_path
from ..registry.ids import make_run_id
from ..registry.jobs import update_job
from ..resources.audit import sizing_telemetry
from ..router import split_by_runtime
from ..settings import Settings

if TYPE_CHECKING:
    pass

from .compute_api import (
    authorized_session as _authorized_session,
)
from .compute_api import (
    delete_instance,
    resolve_gce_candidates,
)
from .compute_api import (
    insert_and_wait_running as _insert_and_wait_running,
)
from .compute_api import (
    poll_gce_instance as _poll_gce_instance,
)
from .compute_api import (
    write_status_marker as _write_status_marker,
)
from .plan import GceInstancePlan, plan_gce_job
from .startup_script import build_gce_instance_spec_dict

_log = get_logger(__name__)


def submit_gce(
    cfg: RunConfig,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
    *,
    wait: bool = True,
    models: list[str] | None = None,
    job_id: str | None = None,
    instance_name: str | None = None,
    manage_header: bool = True,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str | None = None,
    accelerator_count: int | None = None,
) -> tuple[str, str, ProbeHandle]:
    """Stage config + code and run on a single Compute Engine VM with zero-orphan teardown.

    Returns ``(run_id, instance_resource_path, probe_handle)``.
    """
    settings = settings or Settings.resolve()
    infra = infra or BatchInfra.resolve()
    if not infra.container_image:
        raise ConfigError(
            "GCE runtime requires SF_CONTAINER_IMAGE to be set (see docker/Dockerfile)."
        )

    run_id = make_run_id(cfg)
    python_models, _ = split_by_runtime(cfg)
    if models is not None:
        allow = set(models)
        python_models = [m for m in python_models if m in allow]
    if not python_models:
        raise ConfigError(
            "submit_gce called with a config that has no Python-runtime models to execute."
        )

    code_bucket = infra.code_bucket
    package_uri, _ = staging.stage_code(code_bucket)
    config_uri = staging.stage_config(cfg, run_id, code_bucket)
    profile = profile_for_run(cfg, settings=settings)

    effective_job_id = instance_name or job_id
    max_run_s = max(600, min(86400, int(infra.batch_job_wait_seconds) + 600))
    base_plan = plan_gce_job(
        cfg,
        python_models,
        run_id=run_id,
        job_id=effective_job_id,
        hardware=hardware,
        gpu_type=gpu_type,
        machine_type=machine_type,
        accelerator_count=accelerator_count,
        image_uri=infra.container_image,
        package_uri=package_uri,
        config_uri=config_uri,
        service_account=infra.compute_sa,
        subnetwork_uri=infra.subnetwork_uri,
        status_bucket=code_bucket,
        max_run_duration_seconds=max_run_s,
        profile=profile,
    )
    sizing = sizing_telemetry(
        base_plan.resource_plan,
        profile=profile,
        family="+".join(pool_families(python_models)) or "cpu",
    )
    try:
        merge_header_telemetry(
            run_id,
            {sizing_telemetry_path(sizing): sizing},
            settings=settings,
        )
    except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
        _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)

    driver_args = build_driver_args(
        config_uri,
        settings,
        models=models,
        manage_header=manage_header,
        provisioned_hardware=base_plan.hardware,
    )

    candidates = resolve_gce_candidates(settings=settings, infra=infra)
    regions = list(dict.fromkeys(c.region for c in candidates))
    policy = cfg.compute.capacity.policy_for("gce")
    ledger = capacity.CapacityLedger(service="gce")

    preflights: dict[str, QuotaPreflight] = {}
    if cfg.compute.capacity.preflight:
        preflights = preflight_gce(base_plan, regions, settings.project_id)
        for region in regions:
            pf = preflights.get(region)
            if pf is not None:
                ledger.preflight.append(pf.to_dict())
                for line in pf.render():
                    _log.info("%s", line)

    usable_candidates = [
        c for c in candidates if not (preflights.get(c.region) and preflights[c.region].blocked)
    ]
    if not usable_candidates:
        usable_candidates = candidates

    session = _authorized_session()
    chosen_zone: str | None = None

    def _attempt(cand: Candidate) -> tuple[str, ProbeHandle, Any, str]:
        if not (cand.zone is not None):
            raise RuntimeError("Invariant failed: cand.zone is not None")
        zone = cand.zone
        plan = (
            base_plan
            if cand.subnetwork_uri == base_plan.subnetwork_uri
            else GceInstancePlan(**{**base_plan.__dict__, "subnetwork_uri": cand.subnetwork_uri})
        )
        _write_status_marker(
            plan.status_bucket,
            plan.status_object,
            {
                "status": "PROVISIONING",
                "exit_code": None,
                "instance": plan.instance_name,
                "zone": zone,
                "detail": "",
            },
        )
        spec_dict = build_gce_instance_spec_dict(
            plan,
            driver_args,
            project_id=settings.project_id,
            zone=zone,
            labels={"run_id": run_id[:63], "runtime": "gce"},
        )
        _log.info(
            "Creating GCE VM %s in %s: %s (%s, TTL=%ds)",
            plan.instance_name,
            zone,
            plan.machine_type,
            plan.accelerator_type if plan.accelerator_count > 0 else "CPU",
            plan.max_run_duration_seconds,
        )
        since = launch_window_start()
        _insert_and_wait_running(session, settings.project_id, zone, spec_dict)
        resource_path = (
            f"projects/{settings.project_id}/zones/{zone}/instances/{plan.instance_name}"
        )
        handle = ProbeHandle(
            runtime="gce",
            native_id=plan.instance_name,
            region=cand.region,
            resource_name=resource_path,
        )
        if effective_job_id is not None:
            try:
                update_job(
                    effective_job_id,
                    settings=settings,
                    merge_telemetry={
                        "probe_handle": handle.to_blob(),
                        "gce_instance": {
                            **plan.to_dict(),
                            "region": cand.region,
                            "zone": zone,
                            "resource_path": resource_path,
                        },
                    },
                )
            except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
        return resource_path, handle, since, zone

    try:
        resource_path, handle, since, chosen_zone = capacity.walk(
            usable_candidates,
            _attempt,
            policy=policy,
            ledger=ledger,
            on_state=capacity.current_publisher(),
        )
    finally:
        if effective_job_id is not None and (ledger.attempts or ledger.preflight):
            try:
                update_job(
                    effective_job_id,
                    settings=settings,
                    merge_telemetry={"capacity": ledger.to_json()},
                )
            except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)

    if wait:
        if not (chosen_zone is not None):
            raise RuntimeError("Invariant failed: chosen_zone is not None")
        t_poll_start = time.monotonic()
        try:
            marker = _poll_gce_instance(
                session,
                settings.project_id,
                chosen_zone,
                base_plan,
                run_id=run_id,
                wait_timeout=float(infra.batch_job_wait_seconds),
                grace_s=int(infra.stall_grace_seconds),
                since=since,
            )
            if effective_job_id is not None:
                from ..batch_telemetry import platform_phases

                phases = platform_phases(
                    marker.get("create_epoch") or since or marker.get("boot_epoch"),
                    marker.get("exec_start_epoch") or marker.get("boot_epoch"),
                    marker.get("end_epoch"),
                )
                if phases.get("execute_s") is None and isinstance(
                    marker.get("execute_s"), int | float
                ):
                    phases["execute_s"] = round(float(marker["execute_s"]), 1)
                if phases.get("total_wall_s") is None:
                    phases["total_wall_s"] = round(max(0.0, time.monotonic() - t_poll_start), 1)
                exec_val = phases.get("execute_s")
                wall_val = phases.get("total_wall_s")
                if (
                    phases.get("provision_s") is None
                    and exec_val is not None
                    and wall_val is not None
                ):
                    phases["provision_s"] = round(max(0.0, wall_val - exec_val), 1)
                try:
                    update_job(
                        effective_job_id,
                        settings=settings,
                        merge_telemetry={"platform": phases},
                    )
                except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                    _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
            if marker.get("status") != "SUCCEEDED":
                detail = marker.get("detail") or f"exit_code={marker.get('exit_code')}"
                raise EngineError(
                    f"GCE instance {base_plan.instance_name} in {chosen_zone} failed: {detail}"
                )
        finally:
            # Layer 3 zero-orphan guarantee: unconditionally delete the VM on exit (404-safe if
            # the guest startup-script trap already self-deleted the instance).
            delete_instance(
                settings.project_id, chosen_zone, base_plan.instance_name, session=session
            )

    return run_id, resource_path, handle


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="scale_forecasting.gce_submit",
        description="Stage config + code and run on a single Compute Engine VM.",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="Path to the run config JSON.")
    src.add_argument("--config-uri", help="gs:// URI of a staged config (portable source).")
    p.add_argument(
        "--n-series",
        type=int,
        default=None,
        help="Override data.series_limit.",
    )
    p.add_argument(
        "--models",
        default=None,
        help="Comma-separated model subset for per-family DAG jobs.",
    )
    p.add_argument(
        "--job-id",
        default=None,
        help="Deterministic job_key (sf-<run_id>-<family>-a<n>).",
    )
    p.add_argument(
        "--instance-name",
        default=None,
        help="Explicit GCE instance name override.",
    )
    p.add_argument(
        "--no-manage-header",
        action="store_true",
        help="Do not start/complete the run_registry header (caller owns it).",
    )
    p.add_argument(
        "--hardware",
        choices=("cpu", "gpu"),
        default=None,
        help="Per-family hardware override ('cpu' or 'gpu').",
    )
    p.add_argument(
        "--gpu-type",
        choices=("T4", "L4", "A100", "A100_80GB"),
        default=None,
        help="Per-family GPU type override ('T4', 'L4', 'A100', or 'A100_80GB').",
    )
    p.add_argument(
        "--machine-type",
        default=None,
        help="Per-family GCE machine type override (e.g. 'n2-standard-8', 'g2-standard-8').",
    )
    p.add_argument(
        "--accelerator-count",
        type=int,
        default=None,
        help="Per-family GPU count per VM override.",
    )
    p.add_argument(
        "--no-wait",
        action="store_true",
        help="Return as soon as the GCE VM reaches RUNNING.",
    )
    return p


def main(argv: list[str] | None = None) -> str:
    from ..config import load_config_uri

    configure_cli_logging()
    require_extra("gcp", purpose="Submitting a GCE single-VM run")
    args = _build_parser().parse_args(argv)
    cfg = load_config_uri(args.config or args.config_uri).with_series_limit(args.n_series)
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    run_id, resource_path, _ = submit_gce(
        cfg,
        wait=not args.no_wait,
        models=models,
        job_id=args.job_id,
        instance_name=args.instance_name,
        manage_header=not args.no_manage_header,
        hardware=args.hardware,
        gpu_type=args.gpu_type,
        machine_type=args.machine_type,
        accelerator_count=args.accelerator_count,
    )
    _log.info("GCE VM run complete: run_id=%s instance=%s", run_id, resource_path)
    return run_id


build_parser = _build_parser
