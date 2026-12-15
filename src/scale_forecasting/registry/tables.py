"""Reaching the deployment — resolve the target dataset, make a client, and make sure it exists.

The infra identity (project / dataset / connection / warehouse) is not on ``RunConfig`` — it is
resolved from the environment via `Settings`, so the identical writer code runs locally under ADC
and on Composer under the runner SA. Every writer and reader in this package takes an optional
``settings=`` for callers that already hold one and otherwise resolves from ``SF_*`` env vars
through `resolve_settings` here. `bigquery_client` is the one place a ``bigquery.Client`` is built,
so the ``[gcp]`` guard is applied uniformly. `ensure_tables` / `ensure_views` render and execute the
deployment DDL; both are idempotent, so setup can run on every deploy.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from google.cloud import bigquery

    from ..config import RunConfig
    from ..settings import Settings


def resolve_settings(settings: Settings | None) -> Settings:
    """Return the passed settings, or resolve from the ``SF_*`` environment."""
    if settings is not None:
        return settings
    from ..settings import Settings as _Settings

    return _Settings.resolve()


def bigquery_client(
    project_id: str,
    *,
    location: str | None = None,
    purpose: str = "Reaching the BigQuery registry",
) -> bigquery.Client:
    """A ``bigquery.Client`` for ``project_id``, behind a BigQuery-client guard.

    Every BigQuery call in the package comes through here rather than constructing the client
    inline. The one behavioural difference from a bare ``bigquery.Client(project=...)`` is the
    failure mode on a core-only install: `errors.require_modules` raises `MissingExtraError` naming
    ``purpose`` and the ``pip install "scale-forecasting[gcp]"`` line, instead of a
    ``ModuleNotFoundError`` from six frames below the registry. ``location`` is forwarded for the
    callers that scope a client to a region (the job-history probes).

    The guard asks for ``google.cloud.bigquery`` alone, not the whole ``[gcp]`` extra, because this
    is called from inside running jobs as well as from the launcher: a Dataproc or Vertex worker
    writes the registry without ever holding the launch clients (``dataproc_v1``, ``aiplatform``)
    the launcher's environment carries. The first version probed the whole extra and failed a
    healthy Serverless batch for a missing Dataproc client it never imported.

    The client class is looked up on the module at call time, so tests that
    ``monkeypatch.setattr(bigquery, "Client", ...)`` see the fake here too.
    """
    from ..errors import require_modules

    require_modules(("google.cloud.bigquery",), extra="gcp", purpose=purpose)
    from google.cloud import bigquery as _bigquery

    return _bigquery.Client(project=project_id, location=location)


def ensure_tables(
    cfg: RunConfig | None = None,
    *,
    settings: Settings | None = None,
    include_source: bool = True,
) -> None:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Create every registry (+ optional source) table if absent (idempotent DDL).

    Renders the deployment DDL for the resolved dataset — native registry (native ``JSON``
    columns) plus, when ``include_source=True`` (the default), both daily source variants,
    ``source_series_iceberg`` (managed Iceberg) and ``source_series_native`` (plain) — and
    executes each statement. Pass ``include_source=False`` when seeding sub-daily ``TIMESTAMP``
    source tables whose ``ds`` column DDL is managed by ``data_gen.seed_spark``. ``cfg`` is
    accepted for signature symmetry with the other writers but is unused — the schema is fixed,
    not config-driven. Raises `RegistryError` on a DDL failure.
    """
    from ..errors import RegistryError
    from .ddl import (
        REGISTRY_TABLE_NAMES,
        SOURCE_TABLE_NAMES,
        render_create_tables,
        render_deployment_ddl,
        render_migrations,
    )
    from .metadata import sync_existing_descriptions

    resolved = resolve_settings(settings)
    # Registry tables land in the registry dataset, source tables in the source dataset. These are
    # the same dataset unless SF_REGISTRY_DATASET_ID says otherwise, so this is a no-op for an
    # existing deployment — but the two families are now addressed separately all the way down.
    if include_source:
        ddl = render_deployment_ddl(
            resolved.registry_dataset_ref,
            connection=resolved.connection,
            warehouse_uri=resolved.warehouse_uri,
            source_dataset=resolved.dataset_ref,
        )
    else:
        ddl = render_create_tables(
            resolved.registry_dataset_ref,
            tables=REGISTRY_TABLE_NAMES,
            iceberg=False,
        )
    client = bigquery_client(resolved.project_id)
    for name, statement in ddl.items():
        try:
            client.query(statement).result()
        except Exception as exc:  # re-raised with table context
            raise RegistryError(f"ensure_tables failed creating {name}: {exc}") from exc

    # Additive schema evolution: bring tables created under an older schema up to the current
    # column set (ADD COLUMN IF NOT EXISTS). A fresh CREATE already has every column, so these
    # ALTERs are no-ops on it; on a pre-existing table they back-fill new nullable columns.
    # Each family is migrated against the dataset that holds it.
    migrations = render_migrations(resolved.registry_dataset_ref, tables=REGISTRY_TABLE_NAMES)
    if include_source:
        migrations = {
            **migrations,
            **render_migrations(resolved.dataset_ref, tables=SOURCE_TABLE_NAMES),
        }
    for name, statement in migrations.items():
        try:
            client.query(statement).result()
        except Exception as exc:  # re-raised with table context
            raise RegistryError(f"ensure_tables failed migrating {name}: {exc}") from exc

    # Backfill or refresh table and column descriptions on pre-existing registries created by
    # earlier releases (CREATE TABLE IF NOT EXISTS is a no-op when the table already exists).
    sync_existing_descriptions(client, resolved.registry_dataset_ref, REGISTRY_TABLE_NAMES)
    if include_source:
        sync_existing_descriptions(
            client,
            resolved.dataset_ref,
            (
                *SOURCE_TABLE_NAMES,
                "source_series_covariates_iceberg",
                "source_series_covariates_native",
            ),
        )

    # Curated analyst views sit on top of the tables — create them in the same setup pass so the
    # reviewable read surface (v_run_summary / v_model_leaderboard / diagnostic views) exists.
    ensure_views(settings=resolved)


def ensure_views(
    *, settings: Settings | None = None
) -> None:  # pragma: no cover - GCP I/O, covered by the @gcp round-trip test
    """Create/replace the analyst views over the registry (idempotent).

    Renders the ``CREATE OR REPLACE VIEW`` statements (`registry.views.render_create_views`)
    for the resolved dataset and executes each. Called by `ensure_tables`; safe to call on its
    own to refresh view definitions after a change. Raises `RegistryError` on failure.
    """
    from ..errors import RegistryError
    from .metadata import sync_existing_descriptions
    from .views import VIEW_NAMES, render_create_views

    resolved = resolve_settings(settings)
    views = render_create_views(resolved.registry_dataset_ref)
    client = bigquery_client(resolved.project_id)
    for name, statement in views.items():
        try:
            client.query(statement).result()
        except Exception as exc:  # re-raised with view context
            raise RegistryError(f"ensure_views failed creating {name}: {exc}") from exc
    sync_existing_descriptions(client, resolved.registry_dataset_ref, VIEW_NAMES)


# There is deliberately no `drop_all` here, and no CLI that calls one. Dropping a registry
# wholesale is `bq rm -r -f <project>:<dataset>` (or a handful of `bq rm -f -t` when the registry
# shares a dataset with the source panel) — a one-liner nobody needs us to wrap, and wrapping it
# invites the accident. What the product does ship is the *scoped* teardown: `registry.ops.drop_run`
# and `registry.ops.sweep_orphans`, which delete GCS artifacts before the rows that index them.
# The pure renderer `ddl.render_drop_tables` stays available for callers that want the statements.
