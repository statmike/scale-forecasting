"""GKE submit orchestrator with isolated cleanup, failover walk, and CLI."""

from __future__ import annotations

import argparse
import re
import sys
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from .. import capacity, staging
from ..batch_infra import BatchInfra
from ..commands import build_driver_args
from ..compute_fallback import Candidate
from ..config import RunConfig
from ..engines.ray_io import pool_families
from ..errors import ConfigError, EngineError, configure_cli_logging, get_logger, require_extra
from ..job_outcome import launch_window_start
from ..job_wait import is_stalled
from ..probes.vocabulary import ProbeHandle
from ..profiling.source import profile_for_run
from ..quota.demands import preflight_gke
from ..quota.reconcile import QuotaPreflight
from ..registry.header import merge_header_telemetry, sizing_telemetry_path
from ..registry.ids import make_run_id
from ..registry.jobs import update_job
from ..resources.audit import sizing_telemetry
from ..router import split_by_runtime
from ..settings import Settings

if TYPE_CHECKING:
    from collections.abc import Sequence


from .cluster_api import (
    authorized_session as _authorized_session,
)
from .cluster_api import (
    create_gke_cluster,
    delete_gke_cluster,
    get_gke_cluster,
)
from .k8s_api import GkeK8sClient, k8s_job_state, resolve_gke_candidates
from .manifests import build_k8s_indexed_job_manifest, build_k8s_ray_manifests
from .plan import (
    POLL_INTERVAL_SECONDS as _POLL_INTERVAL_SECONDS,
)
from .plan import (
    WATCHDOG_CHECK_SECONDS as _WATCHDOG_CHECK_SECONDS,
)
from .plan import (
    plan_gke_job,
)

_log = get_logger(__name__)
_ORIG_STAGING = staging
_ORIG_PROFILE_FOR_RUN = profile_for_run
_ORIG_MERGE_HEADER_TELEMETRY = merge_header_telemetry
_ORIG_UPDATE_JOB = update_job
_ORIG_AUTH_SESSION = _authorized_session
_ORIG_PREFLIGHT_GKE = preflight_gke
_ORIG_GET_GKE_CLUSTER = get_gke_cluster
_ORIG_CREATE_GKE_CLUSTER = create_gke_cluster
_ORIG_DELETE_GKE_CLUSTER = delete_gke_cluster
_ORIG_K8S_CLIENT_CLS = GkeK8sClient
_ORIG_PLAN_GKE_JOB = plan_gke_job


def _pick_hook(facade: Any, name: str, current: Any, original: Any) -> Any:
    """Honor monkeypatches applied to either ``gke.submit`` or the ``gke_submit`` facade."""
    if current is not original:
        return current
    return getattr(facade, name, current)


def submit_gke(
    cfg: RunConfig,
    *,
    settings: Settings | None = None,
    infra: BatchInfra | None = None,
    wait: bool = True,
    models: Sequence[str] | None = None,
    job_id: str | None = None,
    gke_mode: str | None = None,
    cluster_name: str | None = None,
    cluster_location: str | None = None,
    keep_cluster: bool = False,
    manage_header: bool = True,
    hardware: str | None = None,
    gpu_type: str | None = None,
    machine_type: str | None = None,
    worker_count: int | None = None,
    accelerator_count: int | None = None,
    wait_timeout_seconds: int | None = None,
) -> tuple[str, str, ProbeHandle]:
    """Stage artifacts, resolve/create GKE cluster, dispatch K8s Job, wait, and clean up.

    Returns ``(run_id, job_name, ProbeHandle)``.
    """
    from ..job_outcome import cells_written

    settings = settings or Settings.resolve()
    infra = infra or BatchInfra.resolve()
    if not infra.container_image:
        raise ConfigError(
            "GKE runtime requires SF_CONTAINER_IMAGE to be set (see docker/Dockerfile)."
        )
    run_id = make_run_id(cfg)

    python_models, _ = split_by_runtime(cfg)
    if models is not None:
        allow = set(models)
        selected_models = [m for m in python_models if m in allow]
    else:
        selected_models = python_models
    if not selected_models:
        raise ConfigError("submit_gke called with no Python-runtime models to execute")

    facade = sys.modules.get("scale_forecasting.gke_submit")
    _staging = _pick_hook(facade, "staging", staging, _ORIG_STAGING)
    _profile_for_run = _pick_hook(facade, "profile_for_run", profile_for_run, _ORIG_PROFILE_FOR_RUN)
    _merge_header_telemetry = _pick_hook(
        facade, "merge_header_telemetry", merge_header_telemetry, _ORIG_MERGE_HEADER_TELEMETRY
    )
    _update_job = _pick_hook(facade, "update_job", update_job, _ORIG_UPDATE_JOB)
    _auth_session_fn = _pick_hook(
        facade, "_authorized_session", _authorized_session, _ORIG_AUTH_SESSION
    )
    _quota_ns = getattr(facade, "quota", None)
    _preflight_gke_fn = (
        preflight_gke
        if preflight_gke is not _ORIG_PREFLIGHT_GKE
        else getattr(_quota_ns, "preflight_gke", preflight_gke)
    )
    _get_gke_cluster = _pick_hook(facade, "get_gke_cluster", get_gke_cluster, _ORIG_GET_GKE_CLUSTER)
    _create_gke_cluster = _pick_hook(
        facade, "create_gke_cluster", create_gke_cluster, _ORIG_CREATE_GKE_CLUSTER
    )
    _delete_gke_cluster = _pick_hook(
        facade, "delete_gke_cluster", delete_gke_cluster, _ORIG_DELETE_GKE_CLUSTER
    )
    _k8s_client_cls = _pick_hook(facade, "GkeK8sClient", GkeK8sClient, _ORIG_K8S_CLIENT_CLS)
    _plan_gke_job = _pick_hook(facade, "plan_gke_job", plan_gke_job, _ORIG_PLAN_GKE_JOB)

    package_uri, _ = _staging.stage_code(infra.code_bucket)
    config_uri = _staging.stage_config(cfg, run_id, infra.code_bucket)
    profile = _profile_for_run(cfg, settings=settings)

    plan = _plan_gke_job(
        cfg,
        selected_models,
        run_id=run_id,
        job_id=job_id,
        gke_mode=gke_mode,
        cluster_name=cluster_name,
        hardware=hardware,
        gpu_type=gpu_type,
        machine_type=machine_type,
        worker_count=worker_count,
        accelerator_count=accelerator_count,
        image_uri=infra.container_image,
        package_uri=package_uri,
        config_uri=config_uri,
        service_account=infra.compute_sa,
        subnetwork_uri=infra.subnetwork_uri,
        profile=profile,
        infra=infra,
    )
    if not wait and plan.ephemeral_cluster and not keep_cluster:
        raise ConfigError(
            "wait=False (--no-wait) is not supported on ephemeral GKE clusters unless "
            "keep_cluster=True: GKE clusters have no server-side idle TTL, so immediate "
            "launcher exit would leak billing resources. Pass wait=True, keep_cluster=True, "
            "or target a standing compute.gke_cluster_name."
        )

    # Record sizing telemetry on the run header (best-effort).
    if plan.resource_plan is not None:
        family_key = "+".join(pool_families(selected_models)) or "cpu"
        sizing = sizing_telemetry(
            plan.resource_plan,
            profile=profile,
            family=family_key,
        )
        try:
            _merge_header_telemetry(
                run_id,
                {
                    sizing_telemetry_path(sizing): sizing,
                    f"gke_job.{family_key}": plan.to_dict(),
                },
                settings=settings,
            )
        except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
            _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)

    driver_args = build_driver_args(
        config_uri,
        settings,
        models=list(models) if models is not None else None,
        manage_header=manage_header,
        provisioned_hardware=plan.hardware,
    )
    labels = {
        "sf-run-id": re.sub(r"[^a-z0-9_-]", "-", run_id.lower())[:63].strip("-"),
    }

    session = _auth_session_fn()
    created_ephemeral_cluster = False
    landed_location = cluster_location or settings.region
    cluster_obj: dict[str, Any] | None = None
    t_submit_start = time.monotonic()
    t_job_start: float | None = None

    if not plan.ephemeral_cluster:
        cluster_obj = _get_gke_cluster(
            settings.project_id,
            landed_location,
            plan.cluster_name,
            session=session,
        )
        if cluster_obj is None:
            raise EngineError(
                f"Standing GKE cluster {plan.cluster_name!r} not found in project "
                f"{settings.project_id!r} (checked location {landed_location!r} and project-wide)"
            )
        landed_location = cluster_obj.get("location") or landed_location
    else:
        candidates = resolve_gke_candidates(cfg, settings=settings, infra=infra)
        regions = list(dict.fromkeys(c.region for c in candidates))
        policy = cfg.compute.capacity.policy_for("gke")
        ledger = capacity.CapacityLedger(service="gke")

        preflights: dict[str, QuotaPreflight] = {}
        if cfg.compute.capacity.preflight:
            preflights = _preflight_gke_fn(plan, regions, settings.project_id)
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

        def _try_create_cluster(cand: Candidate) -> tuple[dict[str, Any], str]:
            cand_plan = (
                plan
                if cand.subnetwork_uri == plan.subnetwork_uri
                else replace(plan, subnetwork_uri=cand.subnetwork_uri or "")
            )
            c = _create_gke_cluster(
                settings.project_id,
                cand.zone or cand.region,
                cand_plan,
                labels=labels,
                session=session,
            )
            return c, (c.get("location") or cand.zone or cand.region)

        try:
            cluster_obj, landed_location = capacity.walk(
                usable_candidates,
                _try_create_cluster,
                policy=policy,
                ledger=ledger,
                on_state=capacity.current_publisher(),
            )
        finally:
            if job_id is not None and (ledger.attempts or ledger.preflight):
                try:
                    _update_job(
                        job_id,
                        settings=settings,
                        merge_telemetry={"capacity": ledger.to_json()},
                    )
                except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                    _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
        created_ephemeral_cluster = True

    landed_region = (
        landed_location.rsplit("-", 1)[0] if landed_location.count("-") >= 2 else landed_location
    )
    resource_name = (
        f"projects/{settings.project_id}/locations/{landed_location}"
        f"/clusters/{plan.cluster_name}/namespaces/{plan.namespace}/jobs/{plan.job_name}"
    )
    handle = ProbeHandle(
        "gke",
        native_id=plan.job_name,
        region=landed_region,
        resource_name=resource_name,
    )

    if job_id:
        try:
            _update_job(
                job_id,
                settings=settings,
                merge_telemetry={
                    "probe_handle": handle.to_blob(),
                    "gke_job": plan.to_dict(),
                },
            )
        except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
            _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)

    _log.info(
        "gke submit: cluster=%s location=%s ephemeral=%s mode=%s job=%s machine=%s workers=%d",
        plan.cluster_name,
        landed_location,
        plan.ephemeral_cluster,
        plan.gke_mode,
        plan.job_name,
        plan.machine_type,
        plan.worker_count,
    )

    head_svc_name: str | None = None
    worker_deploy_name: str | None = None
    auth_secret_name: str | None = None
    submitted_ok = False

    try:
        if not (cluster_obj is not None):
            raise RuntimeError("Invariant failed: cluster_obj is not None")
        with _k8s_client_cls(cluster_obj, session=session) as k8s:
            if plan.gke_mode == "ray":
                ray_manifests = build_k8s_ray_manifests(
                    plan,
                    driver_args,
                    settings=settings,
                    labels=labels,
                )
                if ray_manifests.get("auth_secret") is not None:
                    auth_secret_name = ray_manifests["auth_secret"]["metadata"]["name"]
                    k8s.create_secret(plan.namespace, ray_manifests["auth_secret"])
                if ray_manifests["head_service"] is not None:
                    head_svc_name = ray_manifests["head_service"]["metadata"]["name"]
                    k8s.create_service(plan.namespace, ray_manifests["head_service"])
                if ray_manifests["worker_deployment"] is not None:
                    worker_deploy_name = ray_manifests["worker_deployment"]["metadata"]["name"]
                    k8s.create_deployment(plan.namespace, ray_manifests["worker_deployment"])
                k8s.create_job(plan.namespace, ray_manifests["job"])
            else:
                job_manifest = build_k8s_indexed_job_manifest(
                    plan,
                    driver_args,
                    settings=settings,
                    labels=labels,
                )
                k8s.create_job(plan.namespace, job_manifest)

            submitted_ok = True
            if not wait:
                return run_id, plan.job_name, handle

            t_job_start = time.monotonic()
            timeout_s = (
                wait_timeout_seconds
                if wait_timeout_seconds is not None
                else infra.batch_job_wait_seconds
            )
            grace_s = int(infra.stall_grace_seconds)
            deadline = time.monotonic() + timeout_s
            since = launch_window_start()
            started_wait = time.monotonic()
            last_watchdog = started_wait
            watching = grace_s > 0

            while time.monotonic() < deadline:
                cur_job = k8s.get_job(plan.namespace, plan.job_name)
                state, detail = k8s_job_state(cur_job)
                if state in {"SUCCEEDED", "FAILED"} and job_id:
                    from ..batch_telemetry import platform_phases

                    t_end = time.monotonic()
                    meta = (cur_job or {}).get("metadata") or {}
                    st = (cur_job or {}).get("status") or {}
                    phases = platform_phases(
                        (cluster_obj or {}).get("createTime") or meta.get("creationTimestamp"),
                        st.get("startTime") or meta.get("creationTimestamp"),
                        st.get("completionTime"),
                    )
                    if phases.get("provision_s") is None and t_job_start is not None:
                        phases["provision_s"] = round(max(0.0, t_job_start - t_submit_start), 1)
                    if phases.get("execute_s") is None and t_job_start is not None:
                        phases["execute_s"] = round(max(0.0, t_end - t_job_start), 1)
                    if phases.get("total_wall_s") is None:
                        phases["total_wall_s"] = round(max(0.0, t_end - t_submit_start), 1)
                    try:
                        update_job(
                            job_id,
                            settings=settings,
                            merge_telemetry={"platform": phases},
                        )
                    except Exception as _sup_exc:  # noqa: BLE001 - best-effort guard
                        _log.debug("Suppressed best-effort error in %s: %s", __name__, _sup_exc)
                if state == "SUCCEEDED":
                    _log.info(
                        "gke job %s SUCCEEDED on cluster %s (%s)",
                        plan.job_name,
                        plan.cluster_name,
                        detail,
                    )
                    return run_id, plan.job_name, handle
                if state == "FAILED":
                    pod_logs: list[str] = []
                    for pod in k8s.list_job_pods(plan.namespace, plan.job_name):
                        pname = pod.get("metadata", {}).get("name", "")
                        if pname:
                            log_tail = k8s.get_pod_logs(plan.namespace, pname, tail_lines=60)
                            if log_tail:
                                pod_logs.append(f"--- pod {pname} ---\n{log_tail[-1500:]}")
                    tail_msg = ("\n" + "\n".join(pod_logs)) if pod_logs else ""
                    raise EngineError(
                        f"GKE Job {plan.job_name!r} on cluster {plan.cluster_name!r} FAILED "
                        f"({detail}){tail_msg}"
                    )

                now = time.monotonic()
                if (
                    watching
                    and (now - started_wait) >= grace_s
                    and (now - last_watchdog) >= _WATCHDOG_CHECK_SECONDS
                ):
                    last_watchdog = now
                    elapsed = now - started_wait
                    cells = cells_written(run_id, since=since)
                    if cells:
                        watching = False
                    elif is_stalled(elapsed_s=elapsed, grace_s=grace_s, cells=cells):
                        k8s.delete_job(plan.namespace, plan.job_name)
                        raise EngineError(
                            f"GKE Job {plan.job_name!r} stalled: zero cells landed after "
                            f"{elapsed:.0f}s (stall_grace_seconds={grace_s})"
                        )
                time.sleep(_POLL_INTERVAL_SECONDS)

            k8s.delete_job(plan.namespace, plan.job_name)
            raise EngineError(
                f"GKE Job {plan.job_name!r} on cluster {plan.cluster_name!r} timed out after "
                f"{timeout_s}s"
            )
    finally:
        should_cleanup_k8s = (wait or not submitted_ok) and cluster_obj is not None
        if should_cleanup_k8s:
            try:
                with _k8s_client_cls(cluster_obj, session=session) as k8s_clean:
                    for label_c, fn_c in (
                        ("job", lambda: k8s_clean.delete_job(plan.namespace, plan.job_name)),
                        (
                            "deployment",
                            (
                                lambda: k8s_clean.delete_deployment(
                                    plan.namespace, worker_deploy_name
                                )
                            )
                            if worker_deploy_name
                            else None,
                        ),
                        (
                            "service",
                            (lambda: k8s_clean.delete_service(plan.namespace, head_svc_name))
                            if head_svc_name
                            else None,
                        ),
                        (
                            "secret",
                            (lambda: k8s_clean.delete_secret(plan.namespace, auth_secret_name))
                            if auth_secret_name
                            else None,
                        ),
                    ):
                        if fn_c is None:
                            continue
                        try:
                            fn_c()
                        except Exception as exc:  # noqa: BLE001 - isolate each K8s teardown step
                            _log.warning("gke teardown %s cleanup failed: %r", label_c, exc)
            except Exception as exc:  # noqa: BLE001 - best-effort K8s client cleanup
                _log.warning("gke teardown K8s client unavailable: %r", exc)
        if created_ephemeral_cluster and not keep_cluster and (wait or not submitted_ok):
            _log.info(
                "gke teardown: deleting ephemeral cluster %s in %s",
                plan.cluster_name,
                landed_location,
            )
            _delete_gke_cluster(
                settings.project_id,
                landed_location,
                plan.cluster_name,
                wait=True,
                session=session,
            )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="scale_forecasting.gke_submit",
        description="Submit a forecast run (or family slice) to Google Kubernetes Engine (GKE).",
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="Path to local RunConfig JSON file.")
    src.add_argument("--config-uri", help="gs:// URI of a staged RunConfig JSON.")
    p.add_argument(
        "--models",
        nargs="+",
        help="Optional subset of models to execute (space- or comma-separated).",
    )
    p.add_argument("--job-id", help="Explicit Kubernetes Job name.")
    p.add_argument(
        "--gke-mode",
        choices=["job", "ray"],
        help="GKE execution mode ('job' for K8s Indexed Job, 'ray' for Ray on GKE).",
    )
    p.add_argument("--cluster-name", help="Target an existing GKE cluster by name.")
    p.add_argument("--cluster-location", help="GKE cluster region or zone.")
    p.add_argument(
        "--keep-cluster",
        action="store_true",
        help="Do not tear down an ephemeral GKE cluster on exit.",
    )
    p.add_argument("--hardware", choices=["cpu", "gpu"], help="Hardware override (cpu or gpu).")
    p.add_argument("--gpu-type", help="GPU type override (T4, L4, A100, A100_80GB).")
    p.add_argument("--machine-type", help="GCE machine type override.")
    p.add_argument("--workers", type=int, help="Number of worker pods/nodes.")
    p.add_argument("--accelerator-count", type=int, help="GPUs per worker pod/node.")
    p.add_argument(
        "--no-wait",
        action="store_true",
        help="Return immediately after creating the Kubernetes Job.",
    )
    p.add_argument(
        "--no-manage-header",
        action="store_true",
        help="Contributor mode: do not manage the shared run_registry header.",
    )
    p.add_argument("--wait-timeout", type=int, help="Max seconds to wait for completion.")
    return p


def main(argv: Sequence[str] | None = None) -> None:  # pragma: no cover - CLI entrypoint
    from ..config import load_config, load_config_uri

    configure_cli_logging()
    require_extra("gcp", purpose="Submitting to GKE")
    args = _build_parser().parse_args(argv)
    parsed_models = (
        [tok.strip() for item in args.models for tok in item.split(",") if tok.strip()]
        if args.models is not None
        else None
    )
    cfg = load_config_uri(args.config_uri) if args.config_uri else load_config(args.config)
    submit_gke(
        cfg,
        wait=not args.no_wait,
        models=parsed_models,
        job_id=args.job_id,
        gke_mode=args.gke_mode,
        cluster_name=args.cluster_name,
        cluster_location=args.cluster_location,
        keep_cluster=args.keep_cluster,
        manage_header=not args.no_manage_header,
        hardware=args.hardware,
        gpu_type=args.gpu_type,
        machine_type=args.machine_type,
        worker_count=args.workers,
        accelerator_count=args.accelerator_count,
        wait_timeout_seconds=args.wait_timeout,
    )


build_parser = _build_parser
