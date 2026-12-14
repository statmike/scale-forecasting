"""Idempotency, LaunchPlan, infra resolution, and template URI builders."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..registry.ids import make_run_id
from ..router import split_by_runtime

if TYPE_CHECKING:
    from ..commands import LaunchCommands
    from ..config import Fanout, RunConfig
    from ..dag import DagNode
    from ..profiling.duration import DurationEstimate
    from ..settings import Settings

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Idempotency:
    """Whether a run's config has already been submitted (the pre-submit existence check).

    ``run_id`` is a pure digest of the config, so an unchanged config re-derives the same id — this
    verdict says whether that id already has a header in the registry. ``checked`` is ``False`` when
    the registry couldn't be consulted (no ``SF_*`` env, or no reachable registry): the verdict is
    simply *unknown*, not "new". ``prior_status`` is the existing run's status when ``exists`` (e.g.
    ``COMPLETED``), else ``None``.
    """

    checked: bool
    exists: bool
    prior_status: str | None


@dataclass(frozen=True)
class LaunchPlan:
    """A run resolved to launch-ready form: id, runtime split, fanout, and the launch commands.

    Produced offline by `plan_run` (``staged=False`` — URIs are the *templates* where artifacts will
    land; no GCS is touched) or by `stage_run` (``staged=True`` — artifacts uploaded, URIs real and
    the commands runnable). ``commands`` maps a tier name to its `LaunchCommands`: ``"main"``,
    ``"ray"``, and one ``"spark:<family>"`` per Serverless family (``"spark:statistical"``, …) —
    per-family because each family resolves its own hardware and batch id, so one command cannot
    stand for all of them. It is ``None`` only when the GCP infra identity can't be resolved offline
    (no ``SF_*`` env), in which case the run_id + fanout + runtime split are still returned.

    ``idempotency`` is the exists-vs-new verdict for this config's id; ``force`` records that the
    caller intends to re-run an already-run config (it only shapes the emitted guidance — a re-run
    is idempotent regardless, via dedupe-on-read under the shared ``run_id``).

    ``nodes`` is the run's execution DAG resolved offline (`dag.dag_nodes`): one node per family job
    plus the ensemble, each with its deterministic ``job_key`` and upstream dependencies — the
    plan's cross-system identity map, before anything runs.
    """

    run_id: str
    python_runtime: str
    python_models: list[str]
    bq_models: list[str]
    fanout: Fanout
    staged: bool
    config_uri: str | None
    commands: dict[str, LaunchCommands] | None
    idempotency: Idempotency
    force: bool
    nodes: tuple[DagNode, ...]
    variant_plan: tuple[dict[str, object], ...] = ()
    duration_estimate: DurationEstimate | None = None


@dataclass(frozen=True)
class _RunPlan:
    """The offline-resolvable shape of a run: its id and the per-runtime executed subsets.

    Pure product of the config (`_plan`) — no GCP.
    """

    run_id: str
    python_models: list[str]
    bq_models: list[str]


def _plan(cfg: RunConfig) -> _RunPlan:
    """Resolve the run_id + per-runtime model split (pure and offline).

    Computes ``make_run_id(cfg)`` and `router.split_by_runtime`. Both ``python_runtime="spark"``
    and ``python_runtime="ray"`` are supported (dispatched in `run`); an all-BigQuery config plans
    and runs regardless of ``python_runtime``.
    """
    run_id = make_run_id(cfg)
    python_models, bq_models = split_by_runtime(cfg)
    return _RunPlan(
        run_id=run_id,
        python_models=python_models,
        bq_models=bq_models,
    )


def _check_idempotency(run_id: str, settings: Settings) -> Idempotency:
    """Best-effort pre-submit existence check: has this exact config already run?

    Queries the registry for ``run_id`` (`registry.header.header_status`). Any failure — no registry
    table yet, no reachable BigQuery — degrades to ``checked=False`` (unknown), so a plain offline
    dry-run still returns a plan. The check is advisory: it warns before an accidental duplicate run
    but never blocks one (a re-run is idempotent via dedupe-on-read).
    """
    from ..registry.header import header_status

    try:
        status = header_status(run_id, settings=settings)
    except Exception as _exc:  # noqa: BLE001 - advisory check; unknown on any failure, never fatal
        _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
        return Idempotency(checked=False, exists=False, prior_status=None)
    return Idempotency(checked=True, exists=status is not None, prior_status=status)


def _needs_batch_infra(cfg: RunConfig) -> bool:
    """Does any family in ``cfg`` run on Spark, Vertex, AutoML, GCE, or GKE?"""
    from ..models import get_model

    if cfg.python_runtime in ("spark", "vertex", "vertex_automl", "gce", "gke"):
        return True
    if cfg.python_runtime == "ray" and cfg.compute.ray_mode == "gke":
        return True
    if any(get_model(m).family == "automl" for m in cfg.models):
        return True
    return any(
        fc.runtime in ("spark", "vertex", "vertex_automl", "gce", "gke")
        or (fc.runtime == "ray" and fc.ray_mode == "gke")
        for fc in cfg.compute.families.values()
    )


def _resolve_infra(cfg: RunConfig, infra: object | None) -> object:
    """The runtime's infra identity: the injected ``infra``, else resolved from the ``SF_*`` env.

    Spark, Vertex, GCE, and GKE resolve a `BatchInfra`, pure Vertex Ray resolves a `RayInfra`; both
    carry the ``code_bucket`` the config stages to. Raises `ConfigError` (from ``resolve``) when the
    env is unset — plan emission is best-effort, so `plan_run` catches that and returns a plan
    without commands.
    """
    if infra is not None:
        return infra
    if not _needs_batch_infra(cfg):
        from ..ray_infra import RayInfra

        return RayInfra.resolve()
    from ..batch_infra import BatchInfra

    return BatchInfra.resolve()


def _template_uris(
    cfg: RunConfig, plan: _RunPlan, code_bucket: str
) -> tuple[str, str | None, str | None]:
    """The ``gs://`` URIs a run's artifacts *will* land at (pure — mirrors the staging scheme).

    Returns ``(config_uri, package_uri, launcher_uri)``. The config URI always exists; the
    package/launcher URIs are set whenever a Spark, Vertex CustomJob, GCE, or GKE family has Python
    models (Vertex Ray delivers code via its ``runtime_env`` working dir, not a staged zip). The
    package name carries the code hash from `code_delivery.build_package_zip` — a deterministic
    local build, no network — so the template is byte-faithful to what `staging.stage_code` would
    upload.
    """
    config_uri = f"gs://{code_bucket}/runs/{plan.run_id}.json"
    if not _needs_batch_infra(cfg) or not plan.python_models:
        return config_uri, None, None
    from ..code_delivery import build_package_zip

    _, code_hash = build_package_zip()
    package_uri = f"gs://{code_bucket}/runs/scale_forecasting-{code_hash}.zip"
    launcher_uri = f"gs://{code_bucket}/runs/spark_main.py"
    return config_uri, package_uri, launcher_uri


RunPlan = _RunPlan
plan = _plan
check_idempotency = _check_idempotency
needs_batch_infra = _needs_batch_infra
resolve_infra = _resolve_infra
template_uris = _template_uris
