"""Orphan GCS artifact prefix discovery and cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..errors import get_logger
from . import artifacts
from .artifacts import ArtifactPrefix
from .doctor import known_run_ids as _known_run_ids
from .drop_run import format_plan
from .tables import resolve_settings

if TYPE_CHECKING:
    from ..settings import Settings

_log = get_logger(__name__)


@dataclass(frozen=True)
class SweepPlan:
    """Artifact prefixes under this registry's root with no ``run_registry`` row."""

    registry: str
    root: str
    prefixes: tuple[ArtifactPrefix, ...] = ()
    known_runs: int = 0

    @property
    def object_count(self) -> int:
        return sum(p.object_count for p in self.prefixes)

    @property
    def byte_total(self) -> int:
        return sum(p.byte_total for p in self.prefixes)


def plan_sweep_orphans(
    *, settings: Settings | None = None
) -> SweepPlan:  # pragma: no cover - GCP I/O, @gcp smoke
    """Artifact prefixes under this registry's root with no ``run_registry`` row."""
    resolved = resolve_settings(settings)
    known = _known_run_ids(resolved)
    prefixes = artifacts.list_prefixes(resolved)
    return SweepPlan(
        registry=resolved.registry_dataset_ref,
        root=resolved.artifact_root,
        prefixes=tuple(prefixes[r] for r in artifacts.orphan_run_ids(prefixes, known)),
        known_runs=len(known),
    )


def sweep_orphans(
    *, settings: Settings | None = None, yes: bool = False
) -> SweepPlan:  # pragma: no cover - GCP I/O, @gcp smoke
    """Delete artifact prefixes under *this* registry with no ``run_registry`` row.

    The cleanup for everything stranded before the artifact path carried a registry key. Scoping is
    what makes it safe: the sweep only ever looks under `Settings.artifact_root`, so another
    registry's objects in the same bucket are outside its world, and an object that cannot be
    attributed to a run at all is skipped rather than guessed at.

    Preview by default; ``yes=True`` executes. Returns the plan.
    """
    resolved = resolve_settings(settings)
    plan = plan_sweep_orphans(settings=resolved)
    _log.warning("%s", format_plan(plan))
    if not plan.prefixes:
        return plan
    if not yes:
        _log.warning("DRY RUN — nothing deleted. Re-run with yes=True to execute.")
        return plan
    deleted = artifacts.delete_prefixes(resolved, [p.run_id for p in plan.prefixes])
    _log.warning("swept %d orphan prefixes (%d objects)", len(plan.prefixes), deleted)
    return plan
