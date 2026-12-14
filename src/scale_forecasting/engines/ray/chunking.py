"""Ray task chunk partitioning and remote chunk runner."""

from __future__ import annotations

import zlib
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..spark_io import MODEL_COL as _MODEL_COL
from ..spark_io import run_group

if TYPE_CHECKING:
    import pandas as pd

    from ...config import RunConfig
    from ...settings import Settings
from ...errors import get_logger
from .hardware_catalog import (
    ACCELERATOR_TYPES as _ACCELERATOR_TYPES,
)
from .hardware_catalog import (
    MAX_CHUNKS as _MAX_CHUNKS,
)

_log = get_logger(__name__)


def chunk_cells(
    source: pd.DataFrame, cfg: RunConfig, models: list[str], n_chunks: int
) -> list[pd.DataFrame]:
    """Shard the panel into ``n_chunks`` task-sized pandas frames, one Ray task each (pure).

    **Chunks are assigned by series, not by cell.** Each distinct ``ts_id`` gets a chunk index from
    a stable CRC32 of the id (deterministic across processes, unlike ``hash()``), the index is
    mapped back onto the panel, and one ``groupby`` splits it. The frames come back **untagged** —
    no `_MODEL_COL` — so `run_group` takes its per-series loop over the executed model list. The
    caller must therefore build one runner per pool, with that pool's models, or a chunk would run
    models that belong to the other pool.

    The reason this is not a cross-join. Tagging cells means materializing one copy of the whole
    panel per model on the driver before anything is shipped anywhere: at 2,000 series × 1,460 rows
    × 4 models that measured 8.39 s and +2,416 MB of driver RAM, against 0.52 s and +185 MB for the
    per-series shard — 16× the time and ~13× the incremental memory, for frames that then cost 4×
    the object-store bytes because every row crosses the wire once per model. The cell set is
    identical either way; only who does the replication changes, and a Ray task replicating its own
    handful of series is free.

    **The fallback.** When ``n_chunks > n_series`` there are not enough series to fill the requested
    task count, and the count is not decoration — it is what keeps enough tasks pending for the pool
    to reach its autoscaling ceiling (`tasks_for_ceiling`). So that case cross-joins as before and
    returns *tagged* frames, buying finer-than-series granularity at the cost that made the default
    path expensive. It only fires on small panels, where the cost does not matter.

    Empty chunks are dropped; an empty ``models`` or empty source yields ``[]``. ``n_chunks`` is
    clamped to ``[1, _MAX_CHUNKS]``. **Chunk composition is not part of the contract** — which
    series land together, and whether frames arrive tagged, are implementation details that have
    already changed once. What is contractual: the union of the chunks covers every
    ``(series, model)`` cell exactly once, and each series' full history is in exactly one chunk.
    """
    import pandas as pd

    from ...simplex import has_simplex_models
    from ...worker import is_panel_model

    if source.empty or not models:
        return []

    if (
        cfg.hierarchy.enabled
        or cfg.features.similarity_cluster_feature
        or has_simplex_models(cfg, models)
    ):
        return [source.assign(**{_MODEL_COL: model}).reset_index(drop=True) for model in models]

    panel_models = [m for m in models if is_panel_model(m, cfg)]
    local_models = [m for m in models if m not in panel_models]
    if panel_models:
        panel_chunks = [
            source.assign(**{_MODEL_COL: model}).reset_index(drop=True) for model in panel_models
        ]
        if not local_models:
            return panel_chunks
        local_raw = chunk_cells(source, cfg, local_models, n_chunks)
        local_chunks: list[pd.DataFrame] = []
        for ch in local_raw:
            if _MODEL_COL in ch.columns:
                local_chunks.append(ch)
            else:
                for model in local_models:
                    local_chunks.append(ch.assign(**{_MODEL_COL: model}).reset_index(drop=True))
        return panel_chunks + local_chunks

    id_col = cfg.data.ts_id_col
    n_chunks = max(1, min(n_chunks, _MAX_CHUNKS))
    ids = source[id_col].astype(str)
    distinct = ids.drop_duplicates()

    if n_chunks > len(distinct):
        # Fallback: more tasks wanted than there are series. Cross-join to cell granularity — one
        # tagged copy of the source per model — and shard on the (ts_id, model) key.
        tagged = pd.concat(
            [source.assign(**{_MODEL_COL: model}) for model in models], ignore_index=True
        )
        keys = tagged[id_col].astype(str) + "\x00" + tagged[_MODEL_COL].astype(str)
        assignment = keys.map(lambda k: zlib.crc32(k.encode("utf-8")) % n_chunks)
        return _split_on(tagged, assignment)

    by_id = {ts_id: zlib.crc32(ts_id.encode("utf-8")) % n_chunks for ts_id in distinct}
    return _split_on(source, ids.map(by_id))


def _split_on(frame: pd.DataFrame, assignment: pd.Series) -> list[pd.DataFrame]:
    """Split ``frame`` into one frame per distinct value of ``assignment``, in index order (pure).

    The assignment rides alongside rather than in a column so the returned frames carry exactly the
    columns they arrived with — a chunk is handed straight to `run_group`, which would otherwise
    have to know to drop a helper it never asked for.
    """
    chunks: list[pd.DataFrame] = []
    for _idx, rows in frame.groupby(assignment.to_numpy(), sort=True):
        chunks.append(rows.reset_index(drop=True))
    return chunks


def make_chunk_runner(
    cfg: RunConfig,
    settings: Settings,
    models: list[str] | None = None,
    params_by_model: dict[str, dict[str, Any]] | None = None,
) -> Callable[[pd.DataFrame], pd.DataFrame]:
    """Build the function one Ray task runs: run a chunk's cells, write them, return status.

    The Ray analog of `make_group_runner`. Closes over
    the picklable ``cfg`` + ``settings`` (both frozen → cross the Ray task boundary as plain data,
    the single local/cloud seam without a second env path), calls the shared pure `run_group` on the
    chunk, appends the results with the writer (`write_cells`, task-side, once per chunk — appends
    compose), and returns only the compact status frame so no forecast payload crosses back to the
    driver.

    ``models`` is **load-bearing on the Ray path**, not the parity nicety it is on Spark. Chunks
    from `chunk_cells` arrive untagged, so ``run_group`` takes its per-series loop and runs exactly
    the models in this list — which means a runner must be built per pool, with that pool's models.
    (The one exception is the small-panel fallback, where chunks do carry `_MODEL_COL` and the tag
    wins; passing the pool's list is right either way.)

    ``params_by_model`` is the fleetwide-HPO resolution, captured in the closure like ``cfg`` /
    ``settings`` and forwarded to `run_group` — the Ray twin of the Spark group runner's
    fleetwide threading, so tuned params reach every task without entering ``cfg`` (run_id stable).
    """

    def _run(chunk: pd.DataFrame) -> pd.DataFrame:
        from ...registry.cells import write_cells

        results, status = run_group(chunk, cfg, models, params_by_model)
        if results:
            write_cells(results, settings=settings)
        return status

    return _run


ACCELERATOR_TYPES = _ACCELERATOR_TYPES

split_on = _split_on
