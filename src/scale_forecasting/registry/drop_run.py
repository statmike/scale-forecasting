"""Scoped run teardown: ``plan_drop_run``, ``drop_run``, and safe reverse-order deletion."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..errors import get_logger
from . import artifacts
from .artifacts import ArtifactPrefix
from .ddl import REGISTRY_TABLE_NAMES
from .doctor import human_bytes
from .statuses import LIVE_STATUSES
from .tables import bigquery_client, resolve_settings

if TYPE_CHECKING:
    from ..settings import Settings

_log = get_logger(__name__)


@dataclass(frozen=True)
class DropPlan:
    """Exactly what `drop_run` would delete — the preview, and the thing `drop_run` executes.

    ``blocked`` is the subset of ``run_ids`` whose header is still in a `LIVE_STATUSES` state. A
    non-empty ``blocked`` stops the whole plan (not just those runs): deleting half a batch because
    the other half was busy is a worse outcome than doing nothing and saying why.
    """

    registry: str
    run_ids: tuple[str, ...] = ()
    prefixes: tuple[ArtifactPrefix, ...] = ()
    models: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()

    @property
    def object_count(self) -> int:
        return sum(p.object_count for p in self.prefixes)

    @property
    def byte_total(self) -> int:
        return sum(p.byte_total for p in self.prefixes)

    @property
    def is_empty(self) -> bool:
        """Nothing to do — every named run is unknown to this registry."""
        return not self.run_ids


def blocking_runs(status_by_run: dict[str, str | None]) -> tuple[str, ...]:
    """The subset of runs whose header is in a `LIVE_STATUSES` state, sorted.

    A ``None`` status (no header row) is *not* blocking: an unknown run cannot be in flight, and
    `DropPlan.unknown` reports it separately.
    """
    return tuple(
        sorted(r for r, s in status_by_run.items() if s is not None and s.upper() in LIVE_STATUSES)
    )


def render_delete_rows(
    dataset: str, *, tables: Sequence[str] = REGISTRY_TABLE_NAMES
) -> dict[str, str]:
    """``{table: DELETE ... WHERE run_id IN UNNEST(@run_ids)}`` for a per-run delete.

    Every registry table carries ``run_id``, so one parameterized statement per table covers the
    whole tier. The ids are bound as an **array query parameter**, never interpolated.

    A caveat worth surfacing rather than hiding: BigQuery rejects a ``DELETE`` that matches rows
    still in the Storage Write API streaming buffer (~90 minutes after the append). Dropping a run
    that just finished can therefore fail; `drop_run` re-raises that with a message saying to wait.
    """
    return {
        name: f"DELETE FROM `{dataset}.{name}` WHERE run_id IN UNNEST(@run_ids);" for name in tables
    }


def format_plan(plan: Any) -> str:
    """Render a plan as the operator-facing preview — the exact text a dry run prints."""
    lines: list[str] = []
    if isinstance(plan, DropPlan):
        lines.append(f"drop-run against registry {plan.registry}")
        if plan.unknown:
            lines.append(f"  not in this registry (skipped): {', '.join(plan.unknown)}")
        if plan.blocked:
            lines.append(f"  IN FLIGHT — refusing: {', '.join(plan.blocked)}")
        if plan.run_ids:
            lines.append(f"  runs ({len(plan.run_ids)}): {', '.join(plan.run_ids)}")
            lines.append(f"  rows: DELETE from {len(REGISTRY_TABLE_NAMES)} tables")
        if plan.models:
            lines.append(f"  BQML model objects ({len(plan.models)}): {', '.join(plan.models)}")
    else:
        lines.append(f"sweep-orphans against registry {plan.registry}")
        lines.append(f"  artifact root: {plan.root}")
        lines.append(f"  runs known to the registry: {plan.known_runs}")
        lines.append(
            f"  orphan prefixes ({len(plan.prefixes)}): "
            f"{', '.join(p.run_id for p in plan.prefixes) or '(none)'}"
        )
    lines.append(f"  GCS: {plan.object_count} objects, {human_bytes(plan.byte_total)}")
    return "\n".join(lines)


def statuses_for_runs(
    settings: Settings, run_ids: Sequence[str]
) -> dict[str, str | None]:  # pragma: no cover - GCP I/O, @gcp smoke
    """``{run_id: latest header status or None}`` for the named runs (one query)."""
    from google.cloud import bigquery

    from ..errors import RegistryError

    sql = (
        "SELECT run_id, ARRAY_AGG(status ORDER BY created_at DESC LIMIT 1)[OFFSET(0)] AS status\n"
        f"FROM `{settings.registry_table_ref('run_registry')}`\n"
        "WHERE run_id IN UNNEST(@run_ids)\nGROUP BY run_id"
    )
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ArrayQueryParameter("run_ids", "STRING", list(run_ids))]
    )
    client = bigquery_client(settings.project_id)
    try:
        found = {str(r["run_id"]): r["status"] for r in client.query(sql, job_config).result()}
    except Exception as exc:  # re-raised with registry context
        raise RegistryError(
            f"could not read run statuses from {settings.registry_dataset_ref}: {exc}"
        ) from exc
    return {r: found.get(r) for r in run_ids}


def _run_models(
    settings: Settings, run_ids: Sequence[str]
) -> tuple[str, ...]:  # pragma: no cover - GCP I/O, @gcp smoke
    """The BQML model object ids in this registry belonging to any of ``run_ids``.

    Nothing records these names, so the only way to find them is to list the dataset's models and
    match each back to a run (`bigquery_names.model_object_matches_run`).
    """

    from ..engines.bigquery_names import model_object_matches_run

    client = bigquery_client(settings.project_id)
    try:
        listed = [m.model_id for m in client.list_models(settings.registry_dataset_ref)]
    except Exception as exc:  # noqa: BLE001 - a dataset with no models is fine; a real error is not
        _log.warning("could not list BQML models in %s: %s", settings.registry_dataset_ref, exc)
        return ()
    return tuple(sorted(m for m in listed if any(model_object_matches_run(m, r) for r in run_ids)))


def plan_drop_run(
    run_ids: Sequence[str], *, settings: Settings | None = None
) -> DropPlan:  # pragma: no cover - GCP I/O, @gcp smoke
    """Everything `drop_run` would delete, without deleting any of it.

    Step 1 of the ordering rule: enumerate while the index still exists. A run absent from
    ``run_registry`` lands in ``unknown`` and is dropped from the plan — including its artifacts,
    because an unattributable prefix is `sweep_orphans`' job, not this verb's.
    """
    resolved = resolve_settings(settings)
    statuses = _statuses(resolved, list(run_ids))
    unknown = tuple(sorted(r for r, s in statuses.items() if s is None))
    live = blocking_runs(statuses)
    targets = tuple(sorted(r for r in run_ids if statuses.get(r) is not None))

    prefixes = artifacts.list_prefixes(resolved, targets) if targets else {}
    return DropPlan(
        registry=resolved.registry_dataset_ref,
        run_ids=targets,
        prefixes=tuple(prefixes[r] for r in targets if r in prefixes),
        models=_run_models(resolved, targets) if targets else (),
        blocked=live,
        unknown=unknown,
    )


def drop_run(
    run_ids: Sequence[str],
    *,
    settings: Settings | None = None,
    yes: bool = False,
    force: bool = False,
) -> DropPlan:  # pragma: no cover - GCP I/O, @gcp smoke
    """Delete named run(s) from every tier: GCS artifacts, BQML models, then registry rows.

    The daily verb, and the one that absorbs "prune" — pass as many ids as you like. Preview is the
    default: without ``yes=True`` this plans, logs the preview, and returns without touching
    anything. ``force=True`` overrides the in-flight refusal; check with `sdk.Forecaster.monitor`
    (``probe=True``) first, because a registry row marked ``RUNNING`` can mean either a live job or
    a dead one that never got to write its status.

    Order is artifacts → models → rows, never the reverse: the rows are the only index of which
    objects belong to the run, so deleting them first strands the artifacts permanently.

    Returns the executed plan. Raises `RegistryError` if the delete fails — most usefully when
    BigQuery rejects a ``DELETE`` against rows still in the streaming buffer, which happens for
    roughly 90 minutes after a run finishes writing.
    """
    from google.cloud import bigquery

    from ..errors import RegistryError

    resolved = resolve_settings(settings)
    plan = plan_drop_run(run_ids, settings=resolved)
    _log.warning("%s", format_plan(plan))

    if plan.blocked and not force:
        raise RegistryError(
            f"refusing to drop: {', '.join(plan.blocked)} still in flight. Check with "
            "monitor(probe=True) — a RUNNING row can also be a dead job — then pass force=True."
        )
    if plan.is_empty:
        _log.warning("nothing to drop — none of the named runs are in %s", plan.registry)
        return plan
    if not yes:
        _log.warning("DRY RUN — nothing deleted. Re-run with yes=True to execute.")
        return plan

    # Delete cell tables FIRST while run_registry and artifacts remain intact: BigQuery rejects
    # DELETE on rows still in the Storage Write API streaming buffer (~90 min). Failing here leaves
    # run_registry intact so a later retry still finds and deletes every row and artifact cleanly.
    client = bigquery_client(resolved.project_id)
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ArrayQueryParameter("run_ids", "STRING", list(plan.run_ids))]
    )
    delete_sql = render_delete_rows(resolved.registry_dataset_ref)
    cell_tables = tuple(
        name for name in reversed(REGISTRY_TABLE_NAMES) if name not in ("run_jobs", "run_registry")
    )
    for name in cell_tables:
        try:
            client.query(delete_sql[name], job_config=job_config).result()
        except Exception as exc:  # re-raised with table context
            raise RegistryError(
                f"drop_run failed deleting from {name}: {exc}. If the run just finished, its rows "
                "may still be in the Storage Write API streaming buffer (~90 min), which BigQuery "
                "will not let a DELETE touch — wait and retry."
            ) from exc

    # Once cell tables are cleared, delete GCS artifacts and BQML models while run_registry still
    # indexes the run, then delete run_jobs and finally run_registry last.
    deleted = artifacts.delete_prefixes(resolved, plan.run_ids)
    _log.warning("deleted %d artifact objects", deleted)

    for model_id in plan.models:
        ref = f"{resolved.registry_dataset_ref}.{model_id}"
        try:
            client.query(f"DROP MODEL IF EXISTS `{ref}`;").result()
        except Exception as exc:  # noqa: BLE001 - best-effort, reported and continued
            _log.warning("could not drop model %s: %s", ref, exc)

    for name in ("run_jobs", "run_registry"):
        if name not in delete_sql:
            continue
        try:
            client.query(delete_sql[name], job_config=job_config).result()
        except Exception as exc:  # re-raised with table context
            raise RegistryError(f"drop_run failed deleting from {name}: {exc}") from exc
    _log.warning("dropped %d run(s) from %s", len(plan.run_ids), plan.registry)
    return plan


_statuses = statuses_for_runs
