"""Vertex AI multi-VM topology, deterministic series range sharding, and LPT ordering."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pandas as pd

from ...errors import ConfigError, get_logger
from ...worker import is_panel_model
from .. import ray_io
from ..ray_engine import (
    create_read_session as _create_read_session,
)
from ..ray_engine import (
    limit_series as _limit_series,
)
from ..ray_engine import (
    needed_columns as _needed_columns,
)
from ..ray_engine import (
    read_source_series as _read_source_series,
)
from ..ray_engine import (
    read_streams as _read_streams,
)

if TYPE_CHECKING:
    from ...config import RunConfig
    from ...settings import Settings

from types import MappingProxyType

_log = get_logger(__name__)


_WORKERPOOL_RE = re.compile(r"^workerpool(\d+)$")
_RAY_READ_SOURCE_SERIES = _read_source_series
RAY_READ_SOURCE_SERIES = _RAY_READ_SOURCE_SERIES

# Relative per-model cost weights for intra-VM Longest-Processing-Time-First (LPT) chunk ordering
# when unprofiled. Heavy iterative / tree models start first in ThreadPoolExecutor so slow tail fits
# never serialize at the end of a VM run.
_MODEL_LPT_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "sarimax": 10.0,
        "auto_arima": 9.0,
        "prophet": 8.0,
        "neuralprophet": 8.0,
        "tft": 8.0,
        "patchtst": 7.0,
        "tide": 6.0,
        "tsmixer": 6.0,
        "chronos2": 5.0,
        "timesfm_torch": 5.0,
        "chronos_bolt": 4.0,
        "xgboost": 4.0,
        "lightgbm": 3.0,
        "ets": 2.5,
        "theta": 1.5,
        "seasonal_naive": 1.0,
        "naive_mean": 1.0,
    }
)


@dataclass(frozen=True)
class WorkerTopology:
    """One worker's 0-based ``rank`` inside a ``world_size`` worker pool (pure)."""

    rank: int = 0
    world_size: int = 1
    source: str = "single"

    def __post_init__(self) -> None:
        if self.world_size < 1:
            raise ConfigError(f"world_size must be >= 1, got {self.world_size}")
        if not (0 <= self.rank < self.world_size):
            raise ConfigError(
                f"worker rank {self.rank} is out of bounds for world_size={self.world_size}"
            )

    @property
    def is_primary(self) -> bool:
        """True for rank 0."""
        return self.rank == 0

    @property
    def is_distributed(self) -> bool:
        """True when more than one worker participates in the job."""
        return self.world_size > 1

    def to_dict(self) -> dict[str, Any]:
        return {"rank": self.rank, "world_size": self.world_size, "source": self.source}


def _pool_sort_key(pool_name: str) -> tuple[int, int, str]:
    """Order ``workerpool0``, ``workerpool1``, ... numerically before non-standard pool names."""
    match = _WORKERPOOL_RE.match(pool_name)
    if match is not None:
        return (0, int(match.group(1)), pool_name)
    role_order = {"chief": 0, "master": 1, "worker": 2, "ps": 3, "evaluator": 4}
    if pool_name in role_order:
        return (1, role_order[pool_name], pool_name)
    return (2, 0, pool_name)


def resolve_worker_topology(
    worker_rank: int | None = None,
    worker_count: int | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> WorkerTopology:
    """Resolve ``(rank, world_size)`` from args, env vars, or Vertex AI ``CLUSTER_SPEC`` (pure).

    Precedence:
    1. Explicit ``worker_rank`` / ``worker_count`` arguments (`--worker-rank` / `--worker-count`).
    2. Explicit environment variables ``SF_WORKER_RANK`` / ``SF_WORKER_COUNT``.
    3. Kubernetes Indexed Job environment variables ``JOB_COMPLETION_INDEX`` /
       ``JOB_COMPLETION_TOTAL`` (or ``JOB_COMPLETION_COUNT`` / ``SF_WORKER_COUNT``).
    4. Vertex AI ``CLUSTER_SPEC`` JSON (`{"cluster": {"workerpool0": [...], "workerpool1": [...]},
       "task": {"type": "workerpool1", "index": 0}}`).
    5. Single-machine fallback ``WorkerTopology(rank=0, world_size=1, source="single")``.
    """
    env = os.environ if environ is None else environ

    if worker_rank is not None or worker_count is not None:
        resolved_count = int(worker_count) if worker_count is not None else 1
        resolved_rank = int(worker_rank) if worker_rank is not None else 0
        return WorkerTopology(rank=resolved_rank, world_size=resolved_count, source="cli")

    if "SF_WORKER_RANK" in env or "SF_WORKER_COUNT" in env:
        try:
            r = int(env["SF_WORKER_RANK"]) if "SF_WORKER_RANK" in env else 0
            w = int(env["SF_WORKER_COUNT"]) if "SF_WORKER_COUNT" in env else max(1, r + 1)
            return WorkerTopology(rank=r, world_size=w, source="env")
        except ValueError as exc:
            raise ConfigError(
                f"invalid worker topology in environment "
                f"(SF_WORKER_RANK={env.get('SF_WORKER_RANK')!r}, "
                f"SF_WORKER_COUNT={env.get('SF_WORKER_COUNT')!r}): {exc}"
            ) from exc

    if "JOB_COMPLETION_INDEX" in env:
        try:
            r = int(env["JOB_COMPLETION_INDEX"])
            raw_w = (
                env.get("JOB_COMPLETION_TOTAL")
                or env.get("JOB_COMPLETION_COUNT")
                or env.get("SF_WORKER_COUNT")
            )
            w = int(raw_w) if raw_w is not None else max(1, r + 1)
            return WorkerTopology(rank=r, world_size=w, source="k8s_indexed_job")
        except ValueError as exc:
            raise ConfigError(
                f"invalid Kubernetes Indexed Job topology "
                f"(JOB_COMPLETION_INDEX={env.get('JOB_COMPLETION_INDEX')!r}): {exc}"
            ) from exc

    raw_spec = env.get("CLUSTER_SPEC")
    if raw_spec:
        try:
            spec = json.loads(raw_spec)
            cluster = spec.get("cluster") or {}
            task = spec.get("task") or {}
            task_type = str(task.get("type", "workerpool0"))
            task_index = int(task.get("index", 0))
            if isinstance(cluster, dict) and cluster:
                ordered_pools = sorted(cluster.keys(), key=_pool_sort_key)
                world_size = sum(len(cluster.get(p) or []) for p in ordered_pools)
                if world_size >= 1 and task_type in cluster:
                    offset = sum(
                        len(cluster.get(p) or [])
                        for p in ordered_pools[: ordered_pools.index(task_type)]
                    )
                    rank = offset + task_index
                    return WorkerTopology(
                        rank=rank, world_size=world_size, source="vertex_cluster_spec"
                    )
        except (ValueError, TypeError, KeyError) as exc:
            _log.warning("could not parse CLUSTER_SPEC (%r); defaulting to single worker", exc)

    return WorkerTopology(rank=0, world_size=1, source="single")


def _is_dedicated_vm_model_set(cfg: RunConfig, models: Sequence[str]) -> bool:
    """True when ``models`` should auto-expand ``workers=1`` to ``len(models)`` dedicated VMs.

    Global/hybrid panel models (`tide`, `tft`, `tsmixer`, `patchtst`, and `neuralprophet` with
    `global_fit=True`) fit across the entire series panel simultaneously, and trained `models-dl`
    deep-learning models (PyTorch Lightning trainers) get their own dedicated VM when multiple
    models run in one job rather than sharing a single VM sequentially. Zero-shot foundation models
    (`optional_extra == "models-foundation"`: `chronos_bolt`, `chronos2`, `timesfm_torch`) default
    to a single shared VM (`workers = 1`) with bounded LRU checkpoint caching, and scale out across
    workers only when `workers > 1` is explicitly requested (or when paired with trained
    `models-dl` models).
    """
    from ...models import get_model

    if not models:
        return False
    if all(get_model(m).optional_extra == "models-foundation" for m in models):
        return False
    return all(is_panel_model(m, cfg) or get_model(m).family == "deep_learning" for m in models)


def models_sharded_across_workers(cfg: RunConfig, models: Sequence[str]) -> bool:
    """True when multi-VM workers partition ``models`` by model index (each on the full panel).

    Happens in three cases:
    1. ``cfg.hierarchy.enabled`` is True — `reconcile_panel_results` reconciles each `model_type`
       independently across the entire series tree, so different VMs can run different models on the
       full panel in parallel.
    2. Every model in ``models`` is a panel (`global`/`hybrid`) model.
    3. Multiple `deep_learning` / panel models run in the same job (`len(models) > 1` and
       `_is_dedicated_vm_model_set`), giving each deep-learning model its own dedicated VM on the
       full panel.
    """
    from ...simplex import has_simplex_models

    if not models:
        return False
    if cfg.hierarchy.enabled or has_simplex_models(cfg, models):
        return True
    if all(is_panel_model(m, cfg) for m in models):
        return True
    return len(models) > 1 and _is_dedicated_vm_model_set(cfg, models)


def effective_worker_count(
    cfg: RunConfig,
    models: Sequence[str],
    requested_workers: int,
    *,
    n_series: int | None = None,
) -> int:
    """Resolve the effective VM replica count so each worker has non-empty work (pure).

    * **Dedicated per-model VMs for global / deep-learning sets**: when `models` contains $K > 1$
      global or `deep_learning` models (`_is_dedicated_vm_model_set`), a default
      `requested_workers == 1` automatically scales to `len(models)` so each model gets its own
      dedicated VM; an explicit `requested_workers > 1` is capped at `len(models)` when all models
      are panel models (or `models_sharded_across_workers` is True).
    * **Hierarchical reconciliation (`cfg.hierarchy.enabled`)**: models are partitioned across VMs
      while keeping the full hierarchy tree on each VM, so up to `min(requested_workers,
      len(models))` VMs can run in parallel.
    * **Local per-series models (`statistical`, `ml`, or single per-series `neuralprophet`)**:
      series are sharded across VMs, bounded by `n_series` when known.
    """
    if not models:
        return 1
    asked = max(1, int(requested_workers))
    if models_sharded_across_workers(cfg, models):
        if _is_dedicated_vm_model_set(cfg, models) and asked == 1 and len(models) > 1:
            return len(models)
        return min(asked, max(1, len(models)))
    if asked == 1:
        return 1
    if n_series is not None and n_series > 0:
        return min(asked, max(len(models), n_series))
    return asked


def partition_models_for_worker(
    cfg: RunConfig, models: Sequence[str], topology: WorkerTopology
) -> list[str]:
    """Deterministically assign the model subset that ``topology.rank`` should execute (pure).

    * Single worker (`world_size == 1`): executes all ``models``.
    * Model-sharded jobs (`models_sharded_across_workers` — hierarchy enabled, all panel models, or
      multiple deep-learning models): modulo-assigns `models` across workers (`idx % world_size ==
      rank`), with each worker running its assigned model(s) on the full series panel.
    * Mixed / local jobs: any panel models in `models` receive modulo assignment (`panel_idx %
      world_size == rank`), while local per-series models are kept on all active workers and sharded
      by `ts_id` via `shard_series_for_worker`.
    """
    if topology.world_size <= 1:
        return list(models)
    if models_sharded_across_workers(cfg, models):
        return [m for idx, m in enumerate(models) if idx % topology.world_size == topology.rank]
    assigned: list[str] = []
    panel_idx = 0
    for m in models:
        if is_panel_model(m, cfg):
            if panel_idx % topology.world_size == topology.rank:
                assigned.append(m)
            panel_idx += 1
        else:
            assigned.append(m)
    return assigned


def worker_series_slice(sorted_ids: Sequence[str], topology: WorkerTopology) -> list[str]:
    """Return the contiguous slice of ``sorted_ids`` assigned to ``topology.rank`` (pure).

    Partitions ``n = len(sorted_ids)`` into ``world_size`` contiguous, non-overlapping slices
    ``[(n * rank) // world_size : (n * (rank + 1)) // world_size]``. Contiguous slicing enables
    pushing ``ts_id >= '{start_id}' AND ts_id <= '{end_id}'`` directly into the BigQuery Storage
    Read API ``row_restriction`` so each VM in a multi-VM worker pool streams only its own 1/W
    slice of the table over Arrow gRPC.
    """
    if topology.world_size <= 1:
        return list(sorted_ids)
    n = len(sorted_ids)
    start_idx = (n * topology.rank) // topology.world_size
    end_idx = (n * (topology.rank + 1)) // topology.world_size
    return list(sorted_ids[start_idx:end_idx])


def shard_series_for_worker(
    series_or_panel: Sequence[str] | pd.DataFrame,
    topology: WorkerTopology,
    *,
    ts_id_col: str = "ts_id",
) -> list[str] | pd.DataFrame:
    """Deterministically shard a sequence of series IDs or panel into a contiguous slice (pure)."""
    if isinstance(series_or_panel, pd.DataFrame):
        panel = series_or_panel
        if topology.world_size <= 1 or panel.empty:
            return panel
        sorted_ids = sorted(panel[ts_id_col].astype(str).unique())
        assigned = set(worker_series_slice(sorted_ids, topology))
        if not assigned:
            return panel.iloc[0:0].copy()
        return panel[panel[ts_id_col].astype(str).isin(assigned)].reset_index(drop=True)

    sorted_ids = sorted(str(s) for s in series_or_panel)
    return worker_series_slice(sorted_ids, topology)


def _escape_sql_literal(val: str) -> str:
    return val.replace("\\", "\\\\").replace("'", "\\'")


def build_worker_series_range(
    ids: Iterable[Any],
    limit: int | None,
    id_col: str,
    topology: WorkerTopology,
    *,
    hpo_sample_n: int = 0,
) -> tuple[str | None, set[str], int]:
    """Build the BigQuery Storage Read API ``row_restriction`` for ``topology.rank`` (pure).

    Returns ``(row_restriction, worker_ids_set, n_series_total)``:
    - Because ``limited = sorted_ids[:limit]`` is a contiguous prefix of all distinct ``ts_id``s in
      the table and ``worker_list = worker_series_slice(limited, topology)`` is a contiguous
      sub-slice of ``limited``, there is no ``ts_id`` in the source table between ``worker_list[0]``
      and ``worker_list[-1]`` outside ``worker_list``. Thus ``ts_id >= '{start}' AND ts_id <=
      '{end}'`` pushes both ``series_limit`` and the worker's 1/W shard into a single server-side
      Storage Read API filter.
    - When fleetwide HPO is active (``hpo_sample_n > 0``) on a non-zero rank, ``OR ts_id <=
      '{hpo_bound}'`` is included so every worker tunes on the identical first-K series sample
      before filtering to ``worker_ids_set``.
    """
    raw_ids = list(ids)
    if not raw_ids:
        return None, set(), 0
    is_int_ids = all(isinstance(v, int) and not isinstance(v, bool) for v in raw_ids)
    if is_int_ids:
        distinct_raw: list[Any] = sorted(set(raw_ids))
        limited_raw = distinct_raw[:limit] if limit is not None else distinct_raw
        n_series_total = len(limited_raw)
        worker_raw = worker_series_slice(limited_raw, topology)
        worker_set = {str(v) for v in worker_raw}
        if not worker_raw:
            return None, set(), n_series_total
        if topology.world_size <= 1:
            if limit is None or limit >= len(distinct_raw):
                return None, worker_set, n_series_total
            return f"{id_col} <= {limited_raw[-1]}", worker_set, n_series_total
        range_clause = f"{id_col} >= {worker_raw[0]} AND {id_col} <= {worker_raw[-1]}"
        if hpo_sample_n > 0 and topology.rank > 0:
            hpo_idx = min(hpo_sample_n, len(limited_raw)) - 1
            range_clause = f"({range_clause}) OR {id_col} <= {limited_raw[hpo_idx]}"
        return range_clause, worker_set, n_series_total

    distinct = sorted({str(i) for i in raw_ids})
    limited = distinct[:limit] if limit is not None else distinct
    n_series_total = len(limited)
    worker_list = worker_series_slice(limited, topology)
    worker_set = set(worker_list)
    if not worker_list:
        return None, set(), n_series_total

    if topology.world_size <= 1:
        if limit is None or limit >= len(distinct):
            return None, worker_set, n_series_total
        end_esc = _escape_sql_literal(limited[-1])
        return f"{id_col} <= '{end_esc}'", worker_set, n_series_total

    start_esc = _escape_sql_literal(worker_list[0])
    end_esc = _escape_sql_literal(worker_list[-1])
    range_clause = f"{id_col} >= '{start_esc}' AND {id_col} <= '{end_esc}'"
    if hpo_sample_n > 0 and topology.rank > 0:
        hpo_idx = min(hpo_sample_n, len(limited)) - 1
        hpo_esc = _escape_sql_literal(limited[hpo_idx])
        range_clause = f"({range_clause}) OR {id_col} <= '{hpo_esc}'"
    return range_clause, worker_set, n_series_total


def _read_worker_source_series(
    cfg: RunConfig,
    settings: Settings,
    topology: WorkerTopology,
    assigned_models: Sequence[str],
    *,
    all_models: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, set[str] | None, int]:  # pragma: no cover - live GCP I/O
    """Read only ``topology.rank``'s contiguous ``ts_id`` slice via BigQuery Storage Read API.

    For single-VM runs, model-sharded runs (hierarchy / global panel / multi-DL), or custom
    monkeypatched readers, falls back to `_read_source_series` (`worker_ids = None`).
    For multi-VM series-sharded local runs (`topology.world_size > 1`), performs a lightweight
    1-column `ts_id` scan to resolve `[start_id, end_id]` and streams only this worker's 1/W slice
    from BigQuery Storage Read API.
    """
    id_col = cfg.data.ts_id_col
    job_models = all_models if all_models is not None else assigned_models
    _ve_mod = sys.modules.get("scale_forecasting.engines.vertex_engine")
    eff_reader = getattr(_ve_mod, "_read_source_series", _read_source_series)
    eff_sentinel = getattr(_ve_mod, "_RAY_READ_SOURCE_SERIES", _RAY_READ_SOURCE_SERIES)
    needs_full_panel = (
        topology.world_size <= 1
        or models_sharded_across_workers(cfg, job_models)
        or _is_dedicated_vm_model_set(cfg, assigned_models)
        or any(is_panel_model(m, cfg) for m in assigned_models)
        or cfg.compute.ray_read_mode == "ray_data"
        or eff_reader is not eff_sentinel
    )
    if needs_full_panel:
        source = eff_reader(cfg, settings)
        n_total = int(source[id_col].nunique()) if not source.empty else 0
        return source, None, n_total

    from google.cloud.bigquery_storage_v1 import BigQueryReadClient

    read_client = BigQueryReadClient()
    id_session = _create_read_session(
        read_client, cfg, settings, fields=[id_col], row_restriction=None
    )
    id_frame = _read_streams(read_client, id_session, [id_col])
    hpo_sample_n = (
        cfg.hpo.sample_size if (cfg.hpo.enabled and cfg.hpo.granularity == "fleetwide") else 0
    )
    restriction, worker_ids, n_total = build_worker_series_range(
        id_frame[id_col],
        cfg.data.series_limit,
        id_col,
        topology,
        hpo_sample_n=hpo_sample_n,
    )
    if not worker_ids:
        return pd.DataFrame(columns=_needed_columns(cfg)), set(), n_total

    _log.info(
        "vertex read: rank %d/%d pushing contiguous shard row_restriction (%d/%d series): %s",
        topology.rank,
        topology.world_size,
        len(worker_ids),
        n_total,
        restriction,
    )
    cols = _needed_columns(cfg)
    session = _create_read_session(
        read_client, cfg, settings, fields=cols, row_restriction=restriction
    )
    panel = _read_streams(read_client, session, cols)
    if hpo_sample_n == 0:
        panel = panel[panel[id_col].astype(str).isin(worker_ids)].reset_index(drop=True)
    else:
        panel = _limit_series(panel, cfg)
    return panel, worker_ids, n_total


def order_chunks_lpt(
    chunks: Sequence[pd.DataFrame],
    models: Sequence[str] = (),
) -> list[pd.DataFrame]:
    """Order intra-VM chunks Longest-Processing-Time-First (LPT) to minimize tail latency (pure).

    Scores each chunk by its row count weighted by `_MODEL_LPT_WEIGHTS` so heavy models (`sarimax`,
    `auto_arima`, `prophet`, `xgboost`) and longer series histories start first in
    `ThreadPoolExecutor`, while fast chunks (`theta`, `naive_mean`) backfill around them.
    """
    from ...models import base_model_name

    if len(chunks) <= 1:
        return list(chunks)

    default_model_weight = (
        sum(_MODEL_LPT_WEIGHTS.get(base_model_name(m), 2.0) for m in models) or 2.0
    )

    def _chunk_weight(item: tuple[int, pd.DataFrame]) -> tuple[float, int]:
        idx, ch = item
        if ch.empty:
            return (0.0, idx)
        if ray_io._MODEL_COL in ch.columns:
            counts = ch[ray_io._MODEL_COL].astype(str).value_counts()
            score = sum(
                float(cnt) * _MODEL_LPT_WEIGHTS.get(base_model_name(str(m)), 2.0)
                for m, cnt in counts.items()
            )
        else:
            score = float(len(ch)) * default_model_weight
        return (-score, idx)

    return [ch for _, ch in sorted(enumerate(chunks), key=_chunk_weight)]


MODEL_LPT_WEIGHTS = _MODEL_LPT_WEIGHTS
read_worker_source_series = _read_worker_source_series
is_dedicated_vm_model_set = _is_dedicated_vm_model_set
