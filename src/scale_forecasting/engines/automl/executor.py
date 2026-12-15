"""BigQuery staging, stage-1 trial cap watcher, batch predict fallback, and fit/predict "
"execution."""

from __future__ import annotations

import tempfile
import threading
from typing import TYPE_CHECKING, Any

import pandas as pd

from ...errors import EngineError, get_logger
from ...registry.ids import vertex_automl_job_id
from ...registry.tables import bigquery_client

if TYPE_CHECKING:
    from ...config import RunConfig
    from ...settings import Settings

from .planner import (
    AutoMLModelPlan,
)
from .workflow_spec import (
    compile_tabular_workflow_spec,
    extract_pipeline_artifacts,
    parse_batch_predictions_and_explanations,
    training_job_class,
    training_job_kwargs,
    training_run_kwargs,
)

_log = get_logger(__name__)


def _stage_dataframe_to_bq(
    df: pd.DataFrame,
    table_id: str,
    *,
    project_id: str,
    bq_client: Any = None,
) -> str:
    """Upload a staging DataFrame to BigQuery (`WRITE_TRUNCATE`) and return `bq://...` URI."""
    from google.cloud import bigquery

    client = bq_client or bigquery_client(project_id)
    job_config = bigquery.LoadJobConfig(write_disposition="WRITE_TRUNCATE")
    load_job = client.load_table_from_dataframe(df, table_id, job_config=job_config)
    load_job.result()
    return f"bq://{table_id}"


def _drop_bq_tables(table_ids: list[str], *, project_id: str, bq_client: Any = None) -> None:
    """Best-effort cleanup of temporary BigQuery staging and batch-prediction output tables."""

    client = bq_client or bigquery_client(project_id)
    for tid in table_ids:
        clean_id = tid.removeprefix("bq://")
        try:
            client.delete_table(clean_id, not_found_ok=True)
        except Exception as exc:  # noqa: BLE001
            _log.debug("Could not delete temporary BigQuery table %s: %s", clean_id, exc)


def _start_stage1_trial_cap_watcher(
    *,
    project_id: str,
    region: str,
    pipeline_job_id: str,
    max_num_trials: int,
    num_selected_trials: int = 1,
    poll_interval_s: float = 20.0,
) -> threading.Event:
    """Monitor child Stage-1 HyperparameterTuningJob and cancel once `max_num_trials` succeed.

    Vertex AI's precompiled Tabular Workflow KFP template hardcodes `max_trial_count = 300` and
    `MIN_COMPLETED_TRIALS_COUNTS_STAGE_ONE_TUNER = 45`, only exiting early if the child
    `HyperparameterTuningJob` transitions to `JOB_STATE_CANCELLED` / `JOB_STATE_SUCCEEDED`. When a
    user specifies `max_num_trials < 45`, this daemon thread polls the child tuning job linked via
    `vertex-ai-pipelines-run-billing-id` and requests cancellation once `max(max_num_trials,
    num_selected_trials)` trials reach `SUCCEEDED`, allowing `automl-forecasting-stage-1-tuner`
    to immediately write `tuning_result_output` and advance to `automl-forecasting-ensemble-2`.
    """
    stop_event = threading.Event()
    target_trials = max(1, int(max_num_trials), int(num_selected_trials))

    def _watch() -> None:
        try:
            from google.cloud import aiplatform_v1

            api_endpoint = f"{region}-aiplatform.googleapis.com"
            pclient = aiplatform_v1.PipelineServiceClient(
                client_options={"api_endpoint": api_endpoint}
            )
            jclient = aiplatform_v1.JobServiceClient(client_options={"api_endpoint": api_endpoint})
            parent = f"projects/{project_id}/locations/{region}"
            p_name = f"{parent}/pipelineJobs/{pipeline_job_id}"
            billing_id: str | None = None

            while not stop_event.wait(poll_interval_s):
                try:
                    if not billing_id:
                        p = pclient.get_pipeline_job(name=p_name)
                        billing_id = dict(getattr(p, "labels", None) or {}).get(
                            "vertex-ai-pipelines-run-billing-id"
                        )
                        if not billing_id:
                            continue
                    for h in jclient.list_hyperparameter_tuning_jobs(parent=parent):
                        h_labels = dict(getattr(h, "labels", None) or {})
                        if h_labels.get("vertex-ai-pipelines-run-billing-id") != billing_id:
                            continue
                        state_name = getattr(getattr(h, "state", None), "name", "")
                        if state_name in (
                            "JOB_STATE_SUCCEEDED",
                            "JOB_STATE_CANCELLED",
                            "JOB_STATE_CANCELLING",
                            "JOB_STATE_FAILED",
                        ):
                            return
                        if state_name == "JOB_STATE_RUNNING":
                            succeeded = sum(
                                1
                                for t in (getattr(h, "trials", None) or [])
                                if getattr(getattr(t, "state", None), "name", "") == "SUCCEEDED"
                            )
                            if succeeded >= target_trials:
                                _log.info(
                                    "Stage-1 HyperparameterTuningJob %s reached %d/%d succeeded "
                                    "trials; requesting cancellation to advance pipeline %s.",
                                    h.name,
                                    succeeded,
                                    target_trials,
                                    pipeline_job_id,
                                )
                                jclient.cancel_hyperparameter_tuning_job(name=h.name)
                                return
                except Exception as _exc:  # noqa: BLE001 - one HPT job's read failing must not stop the watch of the others
                    _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
                    continue
        except Exception as _exc:  # noqa: BLE001 - the cap watcher is a best-effort optimization; the pipeline finishes without it
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            return

    thread = threading.Thread(
        target=_watch,
        name=f"sf-stage1-cap-{pipeline_job_id[:24]}",
        daemon=True,
    )
    thread.start()
    return stop_event


def _find_reusable_pipeline_artifacts(
    *,
    project_id: str,
    region: str,
    job_prefix: str,
    pipeline_client: Any = None,
) -> dict[str, Any] | None:
    """Return extracted artifacts if any attempt of ``(run_id, model, fold)`` already succeeded.

    When a multi-stage Tabular Workflow run is retried or resumed after a downstream
    ``BatchPredictionJob`` stockout, checking ``PipelineServiceClient`` for an existing
    ``PIPELINE_STATE_SUCCEEDED`` ``PipelineJob`` across attempt numbers (``-aN-`` down to ``-a1-``)
    avoids re-running a multi-hour training pipeline whose model is already uploaded to Vertex AI
    Model Registry.
    """
    import re
    from types import SimpleNamespace

    candidates: list[str] = [vertex_automl_job_id(job_prefix)]
    match = re.search(r"-a(\d+)-", job_prefix)
    if match:
        current_attempt = int(match.group(1))
        for prev in range(current_attempt - 1, 0, -1):
            alt_prefix = re.sub(r"-a\d+-", f"-a{prev}-", job_prefix, count=1)
            alt_id = vertex_automl_job_id(alt_prefix)
            if alt_id not in candidates:
                candidates.append(alt_id)

    try:
        if pipeline_client is None:
            from google.cloud.aiplatform_v1.services.pipeline_service import (
                PipelineServiceClient,
            )

            pipeline_client = PipelineServiceClient(
                client_options={"api_endpoint": f"{region}-aiplatform.googleapis.com"}
            )
    except Exception as _exc:  # noqa: BLE001
        _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
        return None

    for candidate_id in candidates:
        name = f"projects/{project_id}/locations/{region}/pipelineJobs/{candidate_id}"
        try:
            raw_pjob = pipeline_client.get_pipeline_job(name=name)
        except Exception as _exc:  # noqa: BLE001
            _log.debug("Handled fallback exception in %s: %s", __name__, _exc)
            continue
        state_name = getattr(getattr(raw_pjob, "state", None), "name", "")
        if state_name != "PIPELINE_STATE_SUCCEEDED":
            continue
        proxy = SimpleNamespace(
            resource_name=getattr(raw_pjob, "name", name),
            gca_resource=raw_pjob,
        )
        info = extract_pipeline_artifacts(proxy)
        info["pipeline_job_id"] = candidate_id
        info["pipeline_resource_name"] = getattr(raw_pjob, "name", name)
        if info.get("vertex_model_resource_name") or info.get("unmanaged_container_model_uri"):
            _log.info(
                "Reusing completed Tabular Workflow PipelineJob %s (model=%s, tuning_uri=%s).",
                candidate_id,
                info.get("vertex_model_resource_name") or info.get("unmanaged_container_model_uri"),
                info.get("stage_1_tuning_result_artifact_uri"),
            )
            return info
    return None


_BATCH_PREDICT_FALLBACK_SHAPES: tuple[str, ...] = (
    "n1-highmem-8",
    "n1-standard-8",
    "n1-standard-16",
    "n1-highmem-4",
    "n1-standard-4",
)


def _is_batch_predict_stockout(exc: BaseException) -> bool:
    """Return True if ``exc`` indicates a transient GCE machine-type stockout."""
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "MACHINE TYPE TEMPORARILY UNAVAILABLE",
            "ZONE_RESOURCE_POOL_EXHAUSTED",
            "STOCKOUT",
            "CODE: 14",
            "RESOURCE_EXHAUSTED",
        )
    )


def _batch_predict_with_fallback(
    model_resource: Any,
    *,
    job_display_name: str,
    bigquery_source: str,
    bigquery_destination_prefix: str,
    preferred_machine_type: str,
    starting_replica_count: int,
    max_replica_count: int,
    generate_explanation: bool,
) -> Any:
    """Run ``model_resource.batch_predict`` with automatic machine-shape fallback on stockout."""
    candidates: list[str] = []
    for mt in (preferred_machine_type, *_BATCH_PREDICT_FALLBACK_SHAPES):
        if mt and mt not in candidates:
            candidates.append(mt)

    last_exc: BaseException | None = None
    for idx, machine_type in enumerate(candidates):
        display = job_display_name if idx == 0 else f"{job_display_name}-r{idx}"
        try:
            return model_resource.batch_predict(
                job_display_name=display,
                bigquery_source=bigquery_source,
                instances_format="bigquery",
                predictions_format="bigquery",
                bigquery_destination_prefix=bigquery_destination_prefix,
                machine_type=machine_type,
                starting_replica_count=starting_replica_count,
                max_replica_count=max_replica_count,
                generate_explanation=generate_explanation,
                sync=True,
            )
        except Exception as exc:
            last_exc = exc
            if not _is_batch_predict_stockout(exc) or idx == len(candidates) - 1:
                raise
            next_mt = candidates[idx + 1]
            _log.warning(
                "BatchPredictionJob %s encountered GCE machine stockout on %s (%s); "
                "retrying with fallback machine_type=%s.",
                display,
                machine_type,
                exc,
                next_mt,
            )
    if last_exc is not None:  # pragma: no cover
        raise last_exc
    raise RuntimeError("BatchPredictionJob fallback exhausted without running")  # pragma: no cover


def _execute_automl_fit_and_predict(
    plan: AutoMLModelPlan,
    train_df: pd.DataFrame,
    infer_df: pd.DataFrame,
    cfg: RunConfig,
    *,
    settings: Settings,
    job_prefix: str,
    bq_client: Any = None,
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, list[dict[str, Any] | None]],
    dict[str, dict[str, float]],
    dict[str, Any],
]:
    """Run one Vertex AI AutoML / Tabular Workflow fit + BatchPredictionJob and parse outputs."""
    from google.cloud import aiplatform

    from ...hardware import get_aiplatform_init_lock

    client = bq_client or bigquery_client(settings.project_id)
    with get_aiplatform_init_lock():
        aiplatform.init(
            project=settings.project_id,
            location=settings.region,
            staging_bucket=plan.root_dir,
        )

    safe_prefix = job_prefix.replace("-", "_").replace("@", "__")
    staging_dataset = settings.registry_dataset_id
    train_table_id = f"{settings.project_id}.{staging_dataset}._sf_automl_train_{safe_prefix}"
    infer_table_id = f"{settings.project_id}.{staging_dataset}._sf_automl_infer_{safe_prefix}"
    temp_tables = [train_table_id, infer_table_id]
    ds: Any = None

    try:
        infer_bq_uri = _stage_dataframe_to_bq(
            infer_df, infer_table_id, project_id=settings.project_id, bq_client=client
        )

        artifacts_info: dict[str, Any] = {}
        model_resource: Any = None

        if plan.automl_mode == "tabular_workflow":
            reused_info: dict[str, Any] | None = None
            if getattr(aiplatform.PipelineJob, "__module__", "").startswith("google.cloud"):
                reused_info = _find_reusable_pipeline_artifacts(
                    project_id=settings.project_id,
                    region=settings.region,
                    job_prefix=job_prefix,
                )
            if reused_info is not None:
                artifacts_info = reused_info
            else:
                train_bq_uri = _stage_dataframe_to_bq(
                    train_df, train_table_id, project_id=settings.project_id, bq_client=client
                )
                with tempfile.TemporaryDirectory(prefix="sf_automl_") as tmp_dir:
                    template_path, parameter_values = compile_tabular_workflow_spec(
                        plan,
                        project_id=settings.project_id,
                        region=settings.region,
                        train_bq_uri=train_bq_uri,
                        ts_id_col=cfg.data.ts_id_col,
                        date_col=cfg.data.date_col,
                        target_col=cfg.data.target_col,
                        output_dir=tmp_dir,
                    )
                    pipeline_job_id = vertex_automl_job_id(job_prefix)
                    pjob = aiplatform.PipelineJob(
                        display_name=pipeline_job_id,
                        job_id=pipeline_job_id,
                        template_path=template_path,
                        parameter_values=parameter_values,
                        pipeline_root=plan.root_dir,
                        enable_caching=False,
                        project=settings.project_id,
                        location=settings.region,
                    )
                    watcher_stop: threading.Event | None = None
                    if (
                        plan.max_num_trials < 45
                        and not plan.stage_1_tuning_result_artifact_uri
                        and type(pjob).__module__.startswith("google.cloud")
                    ):
                        selected_trials = int(parameter_values.get("num_selected_trials") or 1)
                        watcher_stop = _start_stage1_trial_cap_watcher(
                            project_id=settings.project_id,
                            region=settings.region,
                            pipeline_job_id=pipeline_job_id,
                            max_num_trials=plan.max_num_trials,
                            num_selected_trials=selected_trials,
                        )
                    try:
                        pjob.run(
                            service_account=plan.trainer_service_account,
                            sync=True,
                        )
                    finally:
                        if watcher_stop is not None:
                            watcher_stop.set()
                    artifacts_info = extract_pipeline_artifacts(pjob)
                    artifacts_info["pipeline_job_id"] = pipeline_job_id
                    artifacts_info["pipeline_resource_name"] = getattr(pjob, "resource_name", None)
                    if (
                        not artifacts_info.get("stage_1_tuning_result_artifact_uri")
                        and plan.stage_1_tuning_result_artifact_uri
                    ):
                        artifacts_info["stage_1_tuning_result_artifact_uri"] = (
                            plan.stage_1_tuning_result_artifact_uri
                        )

            if artifacts_info.get("vertex_model_resource_name"):
                model_resource = aiplatform.Model(
                    model_name=artifacts_info["vertex_model_resource_name"],
                    project=settings.project_id,
                    location=settings.region,
                )
            elif artifacts_info.get("unmanaged_container_model_uri"):
                unmanaged_uri = artifacts_info["unmanaged_container_model_uri"]
                with get_aiplatform_init_lock():
                    aiplatform.init(
                        project=settings.project_id,
                        location=settings.region,
                        staging_bucket=plan.root_dir,
                    )
                    model_resource = aiplatform.Model.upload(
                        display_name=str(
                            artifacts_info.get("pipeline_job_id")
                            or vertex_automl_job_id(job_prefix)
                        ),
                        artifact_uri=unmanaged_uri,
                        serving_container_image_uri=(
                            "us-docker.pkg.dev/vertex-ai/automl-tabular/prediction-server:prod"
                        ),
                        project=settings.project_id,
                        location=settings.region,
                        sync=True,
                    )
                artifacts_info["vertex_model_resource_name"] = model_resource.resource_name
        else:
            train_bq_uri = _stage_dataframe_to_bq(
                train_df, train_table_id, project_id=settings.project_id, bq_client=client
            )
            with get_aiplatform_init_lock():
                aiplatform.init(
                    project=settings.project_id,
                    location=settings.region,
                    staging_bucket=plan.root_dir,
                )
                ds = aiplatform.TimeSeriesDataset.create(
                    display_name=f"sf-ds-{job_prefix}",
                    bq_source=train_bq_uri,
                    project=settings.project_id,
                    location=settings.region,
                    sync=True,
                )
                trainer_cls = training_job_class(aiplatform, plan.model_type)
                training_job = trainer_cls(
                    **training_job_kwargs(plan, job_prefix),
                    project=settings.project_id,
                    location=settings.region,
                )
            model_resource = training_job.run(**training_run_kwargs(plan, cfg, ds))
            artifacts_info = {
                "vertex_model_resource_name": getattr(model_resource, "resource_name", None),
                "stage_1_tuning_result_artifact_uri": plan.stage_1_tuning_result_artifact_uri,
            }

        if model_resource is None:
            raise EngineError(
                f"Vertex AI AutoML pipeline for '{plan.model_type}' completed without producing a "
                f"Model resource (artifacts: {artifacts_info})"
            )

        bp_dest_prefix = f"bq://{settings.project_id}.{staging_dataset}"
        bp_job = _batch_predict_with_fallback(
            model_resource,
            job_display_name=f"sf-bp-{job_prefix}",
            bigquery_source=infer_bq_uri,
            bigquery_destination_prefix=bp_dest_prefix,
            preferred_machine_type=plan.evaluation_batch_predict_machine_type,
            starting_replica_count=plan.evaluation_batch_predict_starting_replica_count,
            max_replica_count=plan.evaluation_batch_predict_max_replica_count,
            generate_explanation=plan.enable_explainability,
        )
        output_info = getattr(bp_job, "output_info", None)
        bq_out_table = getattr(output_info, "bigquery_output_table", "") or ""
        bq_out_dataset = (
            getattr(output_info, "bigquery_output_dataset", "")
            or f"bq://{settings.project_id}.{staging_dataset}"
        ).removeprefix("bq://")
        clean_dataset = bq_out_dataset.replace(":", ".")
        full_pred_table = f"{clean_dataset}.{bq_out_table}" if bq_out_table else ""
        if full_pred_table:
            temp_tables.append(full_pred_table)
            if bq_out_table.startswith("predictions_"):
                ts_suffix = bq_out_table.removeprefix("predictions_")
                temp_tables.append(f"{clean_dataset}.errors_{ts_suffix}")
                temp_tables.append(f"{clean_dataset}.errors_validation_{ts_suffix}")

        if not full_pred_table or not full_pred_table.strip():
            raise EngineError(
                "Vertex AutoML BatchPredictionJob returned an empty BigQuery output table"
            )
        bq_pred_df = client.query(f"SELECT * FROM `{full_pred_table}`").to_dataframe()

        expected_dates: dict[str, pd.DatetimeIndex] = {}
        null_infer = infer_df[infer_df[cfg.data.target_col].isna()]
        for tid, grp in null_infer.groupby(cfg.data.ts_id_col, sort=False):
            expected_dates[str(tid)] = pd.DatetimeIndex(pd.to_datetime(grp[cfg.data.date_col]))

        preds_by_s, exps_by_s, global_attrs_by_s = parse_batch_predictions_and_explanations(
            bq_pred_df,
            ts_id_col=cfg.data.ts_id_col,
            date_col=cfg.data.date_col,
            target_col=cfg.data.target_col,
            quantiles=plan.quantiles,
            intervals=[0.8, 0.95],
            expected_dates_by_series=expected_dates,
        )
        return preds_by_s, exps_by_s, global_attrs_by_s, artifacts_info
    finally:
        if ds is not None:
            try:
                ds.delete(sync=False)
            except Exception as exc:  # noqa: BLE001 - best-effort cleanup of temp TimeSeriesDataset
                _log.warning("Could not delete temporary Vertex TimeSeriesDataset: %s", exc)
        _drop_bq_tables(temp_tables, project_id=settings.project_id, bq_client=client)


stage_dataframe_to_bq = _stage_dataframe_to_bq
drop_bq_tables = _drop_bq_tables
start_stage1_trial_cap_watcher = _start_stage1_trial_cap_watcher
find_reusable_pipeline_artifacts = _find_reusable_pipeline_artifacts
BATCH_PREDICT_FALLBACK_SHAPES = _BATCH_PREDICT_FALLBACK_SHAPES
is_batch_predict_stockout = _is_batch_predict_stockout
batch_predict_with_fallback = _batch_predict_with_fallback
execute_automl_fit_and_predict = _execute_automl_fit_and_predict
