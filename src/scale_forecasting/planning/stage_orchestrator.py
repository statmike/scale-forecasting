"""Artifact staging, reproducibility manifest rendering, and Settings resolution."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..errors import ConfigError, get_logger

if TYPE_CHECKING:
    from ..config import RunConfig
    from ..settings import Settings

from .command_assembly import (
    assemble_commands as _assemble_commands,
)
from .command_assembly import (
    emit_plan as _emit_plan,
)
from .command_assembly import (
    lock_profile_source,
)
from .feasibility import (
    file_emitted_rows as _file_emitted_rows,
)
from .feasibility import (
    nodes_with_submit_attempts as _nodes_with_submit_attempts,
)
from .plan_types import (
    LaunchPlan,
)
from .plan_types import (
    check_idempotency as _check_idempotency,
)
from .plan_types import (
    needs_batch_infra as _needs_batch_infra,
)
from .plan_types import (
    plan as _plan,
)
from .plan_types import (
    resolve_infra as _resolve_infra,
)

_log = get_logger(__name__)


def _manifest_dict(result: LaunchPlan, *, created_at: str) -> dict[str, object]:
    """The reproducibility-manifest payload for a staged run (pure — ``created_at`` is caller-set).

    Records the config digest, fan-out, runtime split, both command tiers, the staged config URI,
    and the execution ``dag`` (one entry per family job + the ensemble, each with its deterministic
    ``job_key`` and ``depends_on``) — everything needed to answer "what command produced run X, and
    which jobs did it schedule under what ids?". The timestamp is passed in (not read here) so this
    stays a pure function with no wall-clock.
    """
    commands = {
        name: {"runtime": lc.runtime, "universal": lc.universal, "native": lc.native}
        for name, lc in (result.commands or {}).items()
    }
    dag = [
        {
            "job_key": n.job_key,
            "family": n.family,
            "runtime": n.runtime,
            "models": list(n.models),
            "hardware": n.hardware,
            "gpu_type": n.gpu_type,
            "spark_mode": n.spark_mode,
            "depends_on": list(n.depends_on),
        }
        for n in result.nodes
    ]
    return {
        "run_id": result.run_id,
        "created_at": created_at,
        "dag": dag,
        "python_runtime": result.python_runtime,
        "python_models": result.python_models,
        "bq_models": result.bq_models,
        "fanout": {
            "n_series": result.fanout.n_series,
            "n_models": result.fanout.n_models,
            "n_folds": result.fanout.n_folds,
            "n_cells": result.fanout.n_cells,
        },
        "config_uri": result.config_uri,
        "commands": commands,
        "force": result.force,
        "idempotency": {
            "checked": result.idempotency.checked,
            "exists": result.idempotency.exists,
            "prior_status": result.idempotency.prior_status,
        },
    }


def stage_run(
    cfg: RunConfig,
    *,
    settings: Settings | None = None,
    infra: object | None = None,
    force: bool = False,
) -> LaunchPlan:
    """Stage a run's artifacts to GCS and return the *runnable* launch commands — no submit.

    The "stage" verb: uploads the config (and, for Spark, the code zip + launcher shim) to the code
    bucket, builds the launch commands against those **real** URIs (so they run as-is from any ADC
    box), and writes the reproducibility manifest ``runs/<run_id>.plan.json`` next to the config.
    Unlike `plan_run`, the infra identity is required — staging touches GCS — so a missing ``SF_*``
    env raises rather than degrading; the exists-vs-new verdict (`_check_idempotency`) is therefore
    always resolved. ``force`` shapes only the emitted re-run guidance. Returns the `LaunchPlan`
    with ``staged=True``.
    """
    from datetime import UTC, datetime

    from ..config import estimate_fanout
    from ..dag import dag_nodes, plan_dag, preflight
    from ..profiling.source import check_pinned_source
    from ..staging import stage_config, stage_manifest

    # Refuse an unhonourable config, or an incoherent hardware plan, before anything is staged.
    preflight(cfg)
    # Pin `source: "auto"` to what it resolves to *now*, before the digest — the staged config is
    # the reproducibility artifact, so what actually sized this run has to be written into it.
    settings = settings or resolve_settings()
    # Before the lock, so this only ever judges what a *person* pinned (see `check_pinned_source`).
    check_pinned_source(cfg, settings=settings, force=force)
    cfg = lock_profile_source(cfg, settings=settings)

    plan = _plan(cfg)
    fanout = estimate_fanout(cfg)
    nodes = dag_nodes(plan_dag(cfg))
    idempotency = _check_idempotency(plan.run_id, settings)
    # Staging is the path whose commands a human actually pastes, so the attempt has to be the one
    # a submit would use rather than the planner's attempt 1 — see `_nodes_with_submit_attempts`.
    nodes = _nodes_with_submit_attempts(nodes, plan.run_id, force=force, settings=settings)
    resolved_infra = _resolve_infra(cfg, infra)
    code_bucket: str = resolved_infra.code_bucket  # type: ignore[attr-defined]

    config_uri = stage_config(cfg, plan.run_id, code_bucket)
    package_uri: str | None = None
    launcher_uri: str | None = None
    if _needs_batch_infra(cfg) and plan.python_models:
        from ..batch_infra import BatchInfra
        from ..staging import stage_code

        if not isinstance(resolved_infra, BatchInfra):
            raise ConfigError(
                f"Expected BatchInfra for Spark/Vertex runtime, got {type(resolved_infra).__name__}"
            )
        package_uri, launcher_uri = stage_code(resolved_infra.code_bucket)

    commands = _assemble_commands(
        cfg,
        plan,
        settings,
        resolved_infra,
        nodes,
        config_uri=config_uri,
        package_uri=package_uri,
        launcher_uri=launcher_uri,
    )
    from ..features import variant_diagnostics_for
    from ..profiling.duration import predict_run_duration

    variant_plan = tuple({"model_type": m, **variant_diagnostics_for(m, cfg)} for m in cfg.models)
    duration_estimate = predict_run_duration(cfg)
    result = LaunchPlan(
        run_id=plan.run_id,
        python_runtime=cfg.python_runtime,
        python_models=plan.python_models,
        bq_models=plan.bq_models,
        fanout=fanout,
        staged=True,
        config_uri=config_uri,
        commands=commands,
        idempotency=idempotency,
        force=force,
        nodes=nodes,
        variant_plan=variant_plan,
        duration_estimate=duration_estimate,
    )
    manifest_uri = stage_manifest(
        _manifest_dict(result, created_at=datetime.now(UTC).isoformat()), plan.run_id, code_bucket
    )
    _log.info("wrote run manifest: %s", manifest_uri)
    # Last, once the commands are real and the artifacts are up: record the attempt numbers those
    # commands just spent, so the counter can see a launch this process will never make, and give
    # the run a header if it has none so the repair verbs can reach those rows. `plan_run`
    # deliberately does not do this — a dry preview hands out nothing, and filing rows for it would
    # burn an attempt every time somebody looked at a plan.
    _file_emitted_rows(cfg, nodes, plan.run_id, settings, idempotency=idempotency)
    _emit_plan(result)
    return result


def resolve_settings() -> Settings:
    """Resolve `Settings` from the ``SF_*`` env (raises `ConfigError` when unset)."""
    from ..settings import Settings

    return Settings.resolve()


manifest_dict = _manifest_dict
