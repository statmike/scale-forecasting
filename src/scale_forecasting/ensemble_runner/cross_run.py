"""Cross-run config merging, synthetic run creation, and CLI entrypoint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..errors import get_logger
from ..registry.tables import bigquery_client

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ..config import RunConfig
    from ..settings import Settings

from .batch import (
    run_ensembles,
)
from .queries import cross_run_copy_sql

_log = get_logger(__name__)


def _override_ensemble(cfg: RunConfig, strategies: list[str] | None) -> RunConfig:
    """Return ``cfg`` with its ``ensemble`` block overridden to ``strategies`` (pure).

    ``None`` leaves the config's own ensemble block untouched; a list rebuilds
    `EnsembleConfig` (so the strategies are **re-validated**
    against the known calculated/learned sets and enabled), preserving the original
    ``prune_threshold``. This is what lets one base run be ensembled several ways from the CLI —
    each override is a distinct ``EnsembleConfig`` and thus a distinct ``ensemble_id`` per run.
    """
    from ..config import EnsembleConfig

    if strategies is None:
        return cfg
    # Rebuild via validated model construction so CLI strings are checked against the known
    # strategy set (raises a clear pydantic error on a typo) rather than trusted blindly.
    ensemble = EnsembleConfig.model_validate(
        {
            "enabled": True,
            "strategies": strategies,
            "prune_threshold": cfg.ensemble.prune_threshold,
        }
    )
    return cfg.model_copy(update={"ensemble": ensemble})


def merge_configs_for_ensemble(
    configs: Iterable[RunConfig], strategies: list[str] | None = None
) -> RunConfig:
    """Merge multiple compatible `RunConfig` objects into a single composite config for cross-run
    ensembling (pure).

    Verifies that at least two configs are supplied and that all source configs share the same
    ``data.source_table``, ``data.freq``, ``data.horizon``, and ``backtest`` geometry (`enabled`,
    `n_folds`, `horizon`, `step`), raising `ConfigError` on any mismatch. The returned config uses
    the first config as its base, sets ``models`` to the ordered deduplicated union of models
    across all source configs, merges ``model_params``, and enables the requested ensemble
    ``strategies`` (defaulting to ``["mean", "median", "inverse_error"]`` when neither
    ``strategies`` nor any source config enables strategies).
    """
    from ..config import EnsembleConfig, RunConfig
    from ..errors import ConfigError

    cfg_list = list(configs)
    if len(cfg_list) < 2:
        raise ConfigError(
            f"merge_configs_for_ensemble requires at least 2 source configs; got {len(cfg_list)}."
        )
    first = cfg_list[0]
    merged_models: list[str] = []
    merged_params: dict[str, dict[str, Any]] = {}
    default_strategies: list[str] = []

    for idx, c in enumerate(cfg_list):
        if (c.data.source_table, c.data.freq) != (
            first.data.source_table,
            first.data.freq,
        ):
            raise ConfigError(
                f"cross-run ensemble source config[{idx}] has incompatible data source/freq "
                f"({c.data.source_table}, freq={c.data.freq!r}) vs "
                f"({first.data.source_table}, freq={first.data.freq!r})."
            )
        if c.data.horizon != first.data.horizon:
            raise ConfigError(
                f"cross-run ensemble source config[{idx}] has data.horizon={c.data.horizon}, "
                f"which does not match config[0].data.horizon={first.data.horizon}."
            )
        if (
            c.backtest.enabled != first.backtest.enabled
            or c.backtest.n_folds != first.backtest.n_folds
            or c.backtest.horizon != first.backtest.horizon
            or c.backtest.step != first.backtest.step
        ):
            raise ConfigError(
                f"cross-run ensemble source config[{idx}] has incompatible backtest geometry "
                f"(enabled={c.backtest.enabled}, n_folds={c.backtest.n_folds}, "
                f"horizon={c.backtest.horizon}, step={c.backtest.step}) vs "
                f"(enabled={first.backtest.enabled}, n_folds={first.backtest.n_folds}, "
                f"horizon={first.backtest.horizon}, step={first.backtest.step})."
            )
        for m in c.models:
            if m not in merged_models:
                merged_models.append(m)
        for m, p in c.model_params.items():
            merged_params[m] = dict(p)
        for s in c.ensemble.strategies:
            if s not in default_strategies:
                default_strategies.append(s)

    chosen_strategies = (
        list(strategies)
        if strategies is not None
        else (default_strategies or ["mean", "median", "inverse_error"])
    )
    ensemble = EnsembleConfig.model_validate(
        {
            "enabled": True,
            "strategies": chosen_strategies,
            "prune_threshold": first.ensemble.prune_threshold,
        }
    )
    payload = first.model_dump(mode="python")
    payload["models"] = merged_models
    payload["model_params"] = merged_params
    payload["ensemble"] = ensemble.model_dump(mode="python")
    return RunConfig.model_validate(payload)


def ensemble_cross_runs(
    source_run_ids: Iterable[str],
    strategies: list[str] | None = None,
    *,
    target_run_id: str | None = None,
    settings: Settings | None = None,
) -> str:  # pragma: no cover - GCP I/O, @gcp ensemble smoke
    """Blend base models across multiple completed runs into a consolidated cross-run ensemble.

    Reads the stored `RunConfig` for each run in ``source_run_ids``
    (`registry.reads.read_run_config`), merges them via `merge_configs_for_ensemble`, derives
    ``target_run_id`` (defaulting to ``make_run_id(merged_cfg)``), copies deduplicated base rows
    (``forecast_predictions``, ``backtest_oof``, ``forecast_metadata``) into ``target_run_id`` via
    `cross_run_copy_sql`, records a ``COMPLETED`` header + ``ensemble`` job row in the registry,
    and executes `run_ensembles` so the cross-run ensembles and all contributing base models
    appear side-by-side on ``v_model_leaderboard`` and `review.review_run`. Returns
    ``target_run_id``.
    """
    import time
    from datetime import UTC, datetime

    from google.cloud import bigquery

    from ..config import RunConfig
    from ..errors import ConfigError, get_logger
    from ..registry.header import merge_header_telemetry, update_header, write_header
    from ..registry.ids import make_job_key, make_run_id
    from ..registry.jobs import update_job, write_job
    from ..registry.reads import read_run_config, read_run_summary
    from ..registry.rows import assemble_job_row
    from ..registry.tables import resolve_settings

    run_ids = [str(r).strip() for r in source_run_ids if str(r).strip()]
    if len(run_ids) < 2:
        raise ConfigError(
            f"ensemble_cross_runs requires at least 2 source_run_ids; got {run_ids!r}."
        )
    resolved = resolve_settings(settings)
    configs: list[RunConfig] = []
    for rid in run_ids:
        raw = read_run_config(rid, settings=resolved)
        if raw is None:
            raise ConfigError(f"source run {rid!r} has no stored config in run_registry.")
        configs.append(RunConfig.model_validate(raw))

    merged_cfg = merge_configs_for_ensemble(configs, strategies=strategies)
    out_run_id = target_run_id or make_run_id(merged_cfg)
    log = get_logger(__name__)
    t0 = time.monotonic()
    created_at = datetime.now(UTC)

    existing_summary = read_run_summary(out_run_id, settings=resolved)
    if existing_summary is None:
        write_header(merged_cfg, out_run_id, settings=resolved, status="RUNNING")

    job_key = make_job_key(out_run_id, "ensemble", 1)
    if existing_summary is None:
        write_job(
            assemble_job_row(
                out_run_id,
                "ensemble",
                1,
                created_at,
                runtime="bigquery",
                started_at=created_at,
            ),
            settings=resolved,
        )

    dataset = resolved.registry_dataset_ref
    client = bigquery_client(resolved.project_id)
    copy_params = [
        bigquery.ArrayQueryParameter("source_run_ids", "STRING", run_ids),
        bigquery.ArrayQueryParameter("models", "STRING", list(merged_cfg.models)),
        bigquery.ScalarQueryParameter("target_run_id", "STRING", out_run_id),
        bigquery.ScalarQueryParameter("created_at", "TIMESTAMP", created_at),
    ]
    try:
        for table, dedupe_by in (
            ("forecast_predictions", "src.ts_id, src.model_type, src.forecast_date"),
            ("backtest_oof", "src.ts_id, src.model_type, src.fold_id, src.forecast_date"),
            ("forecast_metadata", "src.ts_id, src.model_type, src.fold_id"),
        ):
            sql = cross_run_copy_sql(dataset, table, "", dedupe_by)
            client.query(
                sql, job_config=bigquery.QueryJobConfig(query_parameters=copy_params)
            ).result()

        run_ensembles(merged_cfg, out_run_id, settings=resolved)
    except Exception as exc:
        err_msg = str(exc)[:500]
        if existing_summary is None:
            failed_at = datetime.now(UTC)
            fail_elapsed = round(time.monotonic() - t0, 3)
            for label, fn in (
                (
                    "job",
                    lambda: update_job(
                        job_key,
                        settings=resolved,
                        status="FAILED",
                        ended_at=failed_at,
                        runtime_seconds=fail_elapsed,
                        failure_reason=err_msg,
                    ),
                ),
                (
                    "header",
                    lambda: update_header(
                        out_run_id,
                        settings=resolved,
                        status="FAILED",
                        runtime_seconds=fail_elapsed,
                    ),
                ),
            ):
                try:
                    fn()
                except Exception as cleanup_exc:  # noqa: BLE001 - preserve original failure
                    log.warning(
                        "cross-run ensemble failure cleanup (%s) failed for %s: %s",
                        label,
                        out_run_id,
                        cleanup_exc,
                    )
        raise
    elapsed = round(time.monotonic() - t0, 3)
    ended_at = datetime.now(UTC)
    if existing_summary is None:
        update_job(
            job_key,
            settings=resolved,
            status="COMPLETED",
            ended_at=ended_at,
            runtime_seconds=elapsed,
        )
        update_header(
            out_run_id,
            settings=resolved,
            status="COMPLETED",
            n_series=merged_cfg.data.series_limit,
            n_models=len(merged_cfg.models),
            runtime_seconds=elapsed,
        )
    try:
        merge_header_telemetry(
            out_run_id,
            {"cross_run_sources": run_ids},
            settings=resolved,
        )
    except Exception as exc:  # noqa: BLE001 - best-effort telemetry
        log.warning("cross_run_sources telemetry not recorded for %s: %s", out_run_id, exc)
    log.info(
        "cross-run ensemble complete: target_run_id=%s sources=%s models=%s strategies=%s",
        out_run_id,
        run_ids,
        merged_cfg.models,
        merged_cfg.ensemble.strategies,
    )
    return out_run_id


def _main(argv: list[str] | None = None) -> None:  # pragma: no cover - thin CLI wrapper
    """``python -m scale_forecasting.ensemble_run [--config c.json] [--run-id …]
    [--source-run-ids r1,r2] [--strategies …]``.

    Re-runs the ensemble stage against an *already-completed* run's base predictions — or blends
    base models across *multiple* completed runs when ``--source-run-ids`` is supplied.
    """
    import argparse

    from .._infra_args import add_infra_args, export_infra_env
    from ..config import load_config
    from ..errors import ConfigError, configure_cli_logging, get_logger, require_extra
    from ..registry.ids import make_run_id
    from ..settings import Settings

    configure_cli_logging()
    require_extra("gcp", purpose="Re-running the ensemble stage")
    parser = argparse.ArgumentParser(
        prog="ensemble_run",
        description="Re-run the ensemble stage for a completed run or across multiple runs.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="path to the run config JSON (required unless --source-run-ids is provided)",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="base run to ensemble (default: derived from --config via make_run_id)",
    )
    parser.add_argument(
        "--source-run-ids",
        default=None,
        help="comma-separated list of 2+ completed run_ids to blend into a cross-run ensemble",
    )
    parser.add_argument(
        "--strategies",
        default=None,
        help="comma-separated override of ensemble.strategies (default: the config's own block)",
    )
    add_infra_args(parser)
    ns = parser.parse_args(argv)
    export_infra_env(ns)

    strategies = (
        [s.strip() for s in ns.strategies.split(",") if s.strip()]
        if ns.strategies is not None
        else None
    )
    if ns.source_run_ids:
        sources = [r.strip() for r in ns.source_run_ids.split(",") if r.strip()]
        out_id = ensemble_cross_runs(
            sources,
            strategies=strategies,
            target_run_id=ns.run_id,
            settings=Settings.resolve(),
        )
        get_logger(__name__).info("ensemble_run cross-run CLI complete: target_run_id=%s", out_id)
        return

    if not ns.config:
        raise ConfigError("ensemble_run requires either --config or --source-run-ids.")
    cfg = _override_ensemble(load_config(ns.config), strategies)
    run_id = ns.run_id or make_run_id(cfg)
    get_logger(__name__).info(
        "ensemble_run CLI: run_id=%s strategies=%s", run_id, cfg.ensemble.strategies
    )
    run_ensembles(cfg, run_id, settings=Settings.resolve())


override_ensemble = _override_ensemble
main = _main
