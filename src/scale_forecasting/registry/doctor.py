"""Registry initialization and read-only health audit (``init``, ``doctor``)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..errors import RegistryError, get_logger
from . import artifacts
from .artifacts import ArtifactPrefix
from .ddl import REGISTRY_TABLE_NAMES
from .statuses import LIVE_STATUSES
from .tables import bigquery_client, resolve_settings

if TYPE_CHECKING:
    from ..settings import Settings

_log = get_logger(__name__)


@dataclass(frozen=True)
class TableStat:
    """One registry table's row count, or ``None`` rows if the table is absent."""

    table: str
    rows: int | None

    @property
    def exists(self) -> bool:
        return self.rows is not None


@dataclass(frozen=True)
class DoctorReport:
    """A read-only picture of one registry: what is in it, and what looks wrong."""

    registry: str
    artifact_root: str
    tables: tuple[TableStat, ...] = ()
    views: tuple[str, ...] = ()
    live_runs: tuple[tuple[str, str], ...] = ()  # (run_id, status)
    orphans: tuple[ArtifactPrefix, ...] = ()
    notes: tuple[str, ...] = field(default=())

    @property
    def missing_tables(self) -> tuple[str, ...]:
        return tuple(t.table for t in self.tables if not t.exists)

    @property
    def healthy(self) -> bool:
        """No missing tables, no in-flight runs, no orphaned artifacts."""
        return not self.missing_tables and not self.live_runs and not self.orphans


def human_bytes(n: int) -> str:
    """``1536`` → ``1.5 KiB``. Preview text only — never parsed."""
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TiB"  # pragma: no cover - unreachable, the loop returns at TiB


def format_doctor(report: DoctorReport) -> str:
    """Render a `DoctorReport` as readable text."""
    lines = [f"registry {report.registry}", f"  artifacts: {report.artifact_root}"]
    for stat in report.tables:
        rows = "MISSING" if stat.rows is None else f"{stat.rows:,} rows"
        lines.append(f"  {stat.table:<22} {rows}")
    lines.append(f"  views: {', '.join(report.views) or '(none)'}")
    if report.live_runs:
        pairs = ", ".join(f"{r} ({s})" for r, s in report.live_runs)
        lines.append(f"  IN FLIGHT ({len(report.live_runs)}): {pairs}")
    if report.orphans:
        objects = sum(p.object_count for p in report.orphans)
        total = human_bytes(sum(p.byte_total for p in report.orphans))
        lines.append(
            f"  ORPHANED artifacts: {len(report.orphans)} prefixes, {objects} objects, {total}"
            " — run sweep_orphans"
        )
    lines.extend(f"  note: {n}" for n in report.notes)
    if report.healthy:
        lines.append("  healthy")
    return "\n".join(lines)


def known_run_ids(settings: Settings) -> set[str]:  # pragma: no cover - GCP I/O, @gcp smoke
    """Every ``run_id`` in this registry's ``run_registry`` (one query)."""

    from ..errors import RegistryError

    sql = f"SELECT DISTINCT run_id FROM `{settings.registry_table_ref('run_registry')}`"
    client = bigquery_client(settings.project_id)
    try:
        return {str(row["run_id"]) for row in client.query(sql).result()}
    except Exception as exc:  # re-raised with registry context
        raise RegistryError(
            f"could not read run ids from {settings.registry_dataset_ref}: {exc}"
        ) from exc


_known_run_ids = known_run_ids


def init(
    *, settings: Settings | None = None, create_dataset: bool = False
) -> str:  # pragma: no cover - GCP I/O, @gcp smoke
    """Create this registry's five tables + eleven views in `Settings.registry_dataset_ref`.

    Idempotent (``CREATE TABLE IF NOT EXISTS`` + ``CREATE OR REPLACE VIEW``) and **registry-only**
    for table creation (also backfills table, view, and column descriptions onto pre-existing
    tables from earlier releases). Point ``SF_REGISTRY_DATASET_ID`` at a new dataset and this is
    how you stand up a second registry.

    Terraform owns dataset creation, so by default this expects the dataset to exist and fails with
    BigQuery's own 404 if it does not. ``create_dataset=True`` is the opt-in escape hatch for a
    registry outside the Terraform state — convenient, and it means the dataset's location and
    labels are not what Terraform would have given it. Returns the registry ref.
    """

    from ..errors import RegistryError
    from .ddl import SOURCE_TABLE_NAMES, render_create_tables, render_migrations
    from .metadata import sync_existing_descriptions
    from .tables import ensure_views

    resolved = resolve_settings(settings)
    client = bigquery_client(resolved.project_id)
    if create_dataset:
        _log.warning(
            "creating dataset %s outside Terraform — its location/labels will not match the "
            "Terraform-managed datasets in this deployment",
            resolved.registry_dataset_ref,
        )
        client.create_dataset(resolved.registry_dataset_ref, exists_ok=True)

    # The registry half of what `tables.ensure_tables` does — CREATE, then the additive ALTERs, so
    # this both stands up a new registry and brings an older one up to the current column set. The
    # five run-collection tables are always native BigQuery, hence `iceberg=False` and no
    # connection. Two passes, not one merged dict: both renderers key on the table name, so merging
    # would drop a CREATE for every table that also has a migration.
    creates = render_create_tables(
        resolved.registry_dataset_ref, iceberg=False, tables=REGISTRY_TABLE_NAMES
    )
    migrations = render_migrations(resolved.registry_dataset_ref, tables=REGISTRY_TABLE_NAMES)
    for stage, statements in (("creating", creates), ("migrating", migrations)):
        for name, statement in statements.items():
            try:
                client.query(statement).result()
            except Exception as exc:  # re-raised with table context
                raise RegistryError(f"init failed {stage} {name}: {exc}") from exc
    sync_existing_descriptions(client, resolved.registry_dataset_ref, REGISTRY_TABLE_NAMES)
    sync_existing_descriptions(
        client,
        resolved.dataset_ref,
        (
            *SOURCE_TABLE_NAMES,
            "source_series_covariates_iceberg",
            "source_series_covariates_native",
        ),
    )
    ensure_views(settings=resolved)
    _log.info("registry ready: %s", resolved.registry_dataset_ref)
    return resolved.registry_dataset_ref


def doctor(*, settings: Settings | None = None) -> DoctorReport:  # pragma: no cover - GCP I/O
    """Read-only health report verifying real BigQuery tables, views, live runs, and orphans."""
    from google.api_core import exceptions as gcp_exc

    from .views import VIEW_NAMES

    resolved = resolve_settings(settings)
    client = bigquery_client(resolved.project_id)
    notes: list[str] = []

    stats: list[TableStat] = []
    for name in REGISTRY_TABLE_NAMES:
        ref = resolved.registry_table_ref(name)
        try:
            tbl = client.get_table(ref)
            stats.append(TableStat(name, int(tbl.num_rows or 0)))
        except gcp_exc.NotFound:
            stats.append(TableStat(name, None))
        except Exception as exc:
            raise RegistryError(f"could not inspect registry table {ref}: {exc}") from exc

    present_views: tuple[str, ...] = ()
    try:
        view_sql = (
            f"SELECT table_name FROM `{resolved.registry_dataset_ref}.INFORMATION_SCHEMA.VIEWS` "
            "ORDER BY table_name"
        )
        found_set = {str(r["table_name"]) for r in client.query(view_sql).result()}
        present_views = tuple(v for v in VIEW_NAMES if v in found_set)
        missing_views = [v for v in VIEW_NAMES if v not in found_set]
        if missing_views:
            notes.append(f"missing analytical views: {', '.join(missing_views)}")
    except gcp_exc.NotFound:
        notes.append("registry dataset not found when checking INFORMATION_SCHEMA.VIEWS")
    except Exception as exc:  # noqa: BLE001 - best-effort view check warning
        _log.warning("Could not query INFORMATION_SCHEMA.VIEWS: %s", exc)
        notes.append(f"view inspection failed: {exc}")

    live: tuple[tuple[str, str], ...] = ()
    orphans: tuple[ArtifactPrefix, ...] = ()
    if all(s.exists for s in stats):
        statuses = ", ".join(f"'{s}'" for s in sorted(LIVE_STATUSES))
        sql = (
            "SELECT run_id, status FROM (\n"
            "  SELECT run_id, status, ROW_NUMBER() OVER "
            "(PARTITION BY run_id ORDER BY created_at DESC) AS rn\n"
            f"  FROM `{resolved.registry_table_ref('run_registry')}`\n"
            f") WHERE rn = 1 AND UPPER(status) IN ({statuses}) ORDER BY run_id"
        )
        live = tuple((str(r["run_id"]), str(r["status"])) for r in client.query(sql).result())
        known = _known_run_ids(resolved)
        prefixes = artifacts.list_prefixes(resolved)
        orphans = tuple(prefixes[r] for r in artifacts.orphan_run_ids(prefixes, known))
    else:
        notes.append("skipped the run/orphan checks — run init first, some tables are missing")

    return DoctorReport(
        registry=resolved.registry_dataset_ref,
        artifact_root=resolved.artifact_root,
        tables=tuple(stats),
        views=present_views,
        live_runs=live,
        orphans=orphans,
        notes=tuple(notes),
    )
