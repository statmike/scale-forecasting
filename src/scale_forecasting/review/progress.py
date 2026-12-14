"""Pure progress assembly from registry headers, jobs, and cell counts (breaks SCC #6)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..dag import group_models_by_family
from ..registry.ids import base_family, is_repair_family
from ..registry.time_parse import parse_ts
from .records import (
    FAMILY_ORDER as _FAMILY_ORDER,
)
from .records import (
    FamilyProgress,
    RunProgress,
)
from .records import (
    family_rank as _family_rank,
)
from .records import (
    num as _num,
)

if TYPE_CHECKING:
    from ..config_schema import RunConfig

# Frozen map of registry status -> progress counter field name.
STATUS_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "full": "n_full",
        "reduced": "n_reduced",
        "unscored": "n_unscored",
        "failed": "n_failed",
    }
)
_STATUS_FIELDS = STATUS_FIELDS


def family_of(model_type: str, ensemble_id: str | None = None) -> str:
    """The family a result row belongs to: ``"ensemble"`` if ``ensemble_id`` is set, else the
    model's registered ``family`` (``"unknown"`` for a name this build no longer registers)."""
    if ensemble_id is not None:
        return "ensemble"
    from ..errors import ModelError
    from ..models import get_model

    try:
        return get_model(model_type).family
    except ModelError:
        return "unknown"


# --- monitor (live) ------------------------------------------------------------


def _last_signal(job_row: dict[str, Any]) -> datetime | None:
    """The most recent timestamp a ``v_run_jobs`` row carries — the family's last registry signal.

    ``ended_at`` → ``started_at`` → ``created_at``, first present wins (they are written in that
    order, so the first present one is the latest). ``None`` when the row has none, or none of them
    parses. Shared by `_assemble_progress`'s ``quiet_seconds`` and, through it, the probe's
    escalation grace — so "how long has this been quiet" has exactly one definition.
    """
    for key in ("ended_at", "started_at", "created_at"):
        ts = parse_ts(job_row.get(key))
        if ts is not None:
            return ts
    return None


def _assemble_progress(
    run_id: str,
    summary: dict[str, Any] | None,
    cfg: RunConfig | None,
    job_rows: list[dict[str, Any]],
    progress_rows: list[dict[str, Any]],
    *,
    now: datetime | None = None,
) -> RunProgress:
    """Compose a `RunProgress` from a run's header, config, job rows, and landed-cell counts (pure).

    The config gives the *denominator* (models per family × series count = expected cells); the job
    rows give each family's runner + status; the progress rows give landed counts and mean fit time.
    With no config (run never ran) this is an empty snapshot carrying just the header status.
    ``now`` is the clock the per-family ``quiet_seconds`` is measured against — injectable so the
    age arithmetic is deterministic offline, and so a caller that probes in the same pass
    (`probes.reconcile.read_and_probe`) reconciles every family against one instant.
    """
    status = (summary or {}).get("status")
    at = now or datetime.now(UTC)
    if cfg is None:
        return RunProgress(run_id, status, None, (), 0, None, None)

    n_series = (summary or {}).get("n_series") or cfg.data.series_limit
    grouped = group_models_by_family(cfg)  # base families → their models, in DAG order
    models_by_family: dict[str, tuple[str, ...]] = {f: tuple(m) for f, m in grouped.items()}
    if cfg.ensemble.enabled:
        models_by_family["ensemble"] = tuple(f"ensemble_{s}" for s in cfg.ensemble.strategies)

    jobs_by_family = {r["family"]: r for r in job_rows}

    # Fold the per-model progress rows up to their family: total landed cells + a cell-weighted mean
    # fit time (Σ mean·n / Σ n is the true mean across cells, robust to uneven per-model counts).
    done: dict[str, int] = {}
    fit_num: dict[str, float] = {}
    fit_den: dict[str, int] = {}
    for r in progress_rows:
        fam = family_of(r["model_type"], r.get("ensemble_id"))
        n = int(r.get("n_cells_done") or 0)
        done[fam] = done.get(fam, 0) + n
        mean_fit = _num(r.get("mean_fit_seconds"))
        if mean_fit is not None and n:
            fit_num[fam] = fit_num.get(fam, 0.0) + mean_fit * n
            fit_den[fam] = fit_den.get(fam, 0) + n

    families: list[FamilyProgress] = []
    for fam in _FAMILY_ORDER:
        if fam not in models_by_family:
            continue
        fam_models = models_by_family[fam]
        n_expected = n_series * len(fam_models) if n_series is not None else None
        n_done = done.get(fam, 0)
        job = jobs_by_family.get(fam, {})
        signal = _last_signal(job)
        families.append(
            FamilyProgress(
                family=fam,
                runtime=job.get("runtime"),
                hardware=job.get("hardware"),
                status=job.get("status"),
                models=fam_models,
                n_expected=n_expected,
                n_done=n_done,
                fraction=(n_done / n_expected if n_expected else None),
                avg_fit_seconds=(fit_num[fam] / fit_den[fam] if fit_den.get(fam) else None),
                runtime_seconds=_num(job.get("runtime_seconds")),
                last_signal_at=signal,
                quiet_seconds=((at - signal).total_seconds() if signal is not None else None),
                device_verdict=job.get("device_verdict"),
            )
        )

    total_done = sum(f.n_done for f in families)
    expected_known = [f.n_expected for f in families if f.n_expected is not None]
    total_expected = sum(expected_known) if len(expected_known) == len(families) else None
    fraction = (total_done / total_expected) if total_expected else None

    # Repair jobs are listed after the families they repair, and after the run totals are taken.
    #
    # A repair is a *job*, not a family: it re-asks a narrowed subset of one family's cells
    # (`dag.narrow_to_models`), and its ``run_jobs`` row carries no record of how large that subset
    # was. So it contributes a job state — runtime, status, quiet time — and deliberately no
    # denominator. Giving it the whole family's expected count would report a finished forty-cell
    # repair as 0.04% done forever, and would poison the run-level fraction with a second copy of a
    # denominator already counted once. Leaving it out of the list entirely was the other option and
    # is worse: `probes.reconcile` and `--cancel` read this snapshot and nothing else, so an omitted
    # repair is a live job neither of them can see or stop.
    #
    # Landed cells are not attributed to it either. The progress rows are per *model*, and a
    # repaired cell and an original cell of the same model are the same row to that query — so a
    # split would have to be invented, and `n_done` on the base family already counts both.
    repairs: list[FamilyProgress] = []
    for r in sorted(job_rows, key=lambda r: _family_rank(str(r.get("family") or ""))):
        fam = str(r.get("family") or "")
        if not is_repair_family(fam):
            continue
        signal = _last_signal(r)
        repairs.append(
            FamilyProgress(
                family=fam,
                runtime=r.get("runtime"),
                hardware=r.get("hardware"),
                status=r.get("status"),
                models=models_by_family.get(base_family(fam), ()),
                n_expected=None,
                n_done=0,
                fraction=None,
                avg_fit_seconds=None,
                runtime_seconds=_num(r.get("runtime_seconds")),
                last_signal_at=signal,
                quiet_seconds=((at - signal).total_seconds() if signal is not None else None),
                device_verdict=r.get("device_verdict"),
            )
        )

    return RunProgress(
        run_id=run_id,
        status=status,
        n_series=n_series,
        families=tuple(families + repairs),
        n_done=total_done,
        n_expected=total_expected,
        fraction=fraction,
    )


assemble_progress = _assemble_progress
last_signal = _last_signal
