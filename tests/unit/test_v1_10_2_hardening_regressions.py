"""Focused offline regression tests for v1.10.2 P0/P1 security, correctness, and scale fixes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from scale_forecasting import notebook_acceptance as na
from scale_forecasting.config import RunConfig
from scale_forecasting.diagnostics import (
    compute_anomalies,
    compute_change_points,
    rollup_time,
)
from scale_forecasting.diagnostics.oof_prep import _estimate_oof_error_rho
from scale_forecasting.errors import ConfigError
from scale_forecasting.holiday_window import (
    build_holiday_window_features,
    extract_holiday_day_ordinals,
)
from scale_forecasting.prescriptive_frames import SparseConstraintBuilder
from scale_forecasting.probes.bigquery_probe import BigQueryProbe
from scale_forecasting.probes.vertex_probes import VertexAutoMLProbe
from scale_forecasting.probes.vocabulary import (
    NATIVE_UNKNOWN,
    ProbeHandle,
)
from scale_forecasting.profiling.duration import (
    calibrate_duration_from_frames,
    predict_run_duration,
)
from scale_forecasting.profiling.numeric import as_optional_int, usable
from scale_forecasting.registry import backup, ddl, lifecycle, reads, rows
from scale_forecasting.settings import Settings


def _dummy_settings() -> Settings:
    return Settings(
        project_id="your-gcp-project-id",
        region="us-central1",
        dataset_id="sf_source",
        registry_dataset_id_override="sf_registry",
        warehouse_uri="gs://your-bucket/warehouse",
        connection="your-gcp-project-id.us-central1.bq-conn",
    )


def test_bigquery_probe_refuses_empty_native_id_without_listing_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-3: Empty native_id must never call list_jobs or cancel unrelated project BQ jobs."""

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("BigQuery client must not be called when native_id is empty")

    monkeypatch.setattr("scale_forecasting.probes.bigquery_probe.bigquery_client", _boom)
    probe = BigQueryProbe()
    settings = _dummy_settings()

    for bad_id in ("", "   "):
        handle = ProbeHandle(runtime="bigquery", region="us-central1", native_id=bad_id)
        check_res = probe.check(handle, settings=settings)
        assert check_res.native_state == NATIVE_UNKNOWN

        cancel_res = probe.cancel(handle, settings=settings)
        assert cancel_res.stopped is False
        assert cancel_res.already_gone is False
        assert "missing BigQuery job_id prefix" in cancel_res.detail


def test_vertex_automl_probe_never_promotes_unknown_state_to_succeeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1-16: An unmapped PipelineJob state must return NATIVE_UNKNOWN, not NATIVE_SUCCEEDED."""
    fake_job = SimpleNamespace(
        state=SimpleNamespace(name="PIPELINE_STATE_FUTURE_UNMAPPED"),
        create_time=None,
        start_time=None,
        end_time=None,
        error=None,
    )
    monkeypatch.setattr(
        "scale_forecasting.automl_submit.pipeline_client",
        lambda _region: object(),
    )
    monkeypatch.setattr(
        VertexAutoMLProbe,
        "_resolve_pipeline_jobs",
        staticmethod(lambda _c, _h, _s: [fake_job]),
    )
    handle = ProbeHandle(runtime="vertex_automl", region="us-central1", native_id="pipe-1")
    res = VertexAutoMLProbe().check(handle, settings=_dummy_settings())
    assert res.native_state == NATIVE_UNKNOWN


@pytest.mark.parametrize(
    ("conn", "uri"),
    [
        ("proj.us.conn`; DROP TABLE x --", "gs://bucket/wh"),
        ("proj.us.conn", "gs://bucket/wh', table_format='X"),
        ("proj.us.conn", "https://not-gcs/wh"),
        ("proj.us.conn", "gs://bucket/wh; DROP TABLE x"),
    ],
)
def test_ddl_iceberg_rejects_unsafe_connection_and_warehouse_uri(conn: str, uri: str) -> None:
    """P0-2: Managed Iceberg DDL must reject SQL-injection payloads in connection/warehouse_uri."""
    with pytest.raises(ValueError):
        ddl.render_create_tables(
            "proj.ds",
            connection=conn,
            warehouse_uri=uri,
            iceberg=True,
            tables=("source_series_iceberg",),
        )


def test_backup_sql_rejects_bool_expiration_and_injection() -> None:
    """P0-2: Snapshot/export SQL renderers reject bool expiration and unsafe identifiers/URIs."""
    with pytest.raises(ValueError):
        backup.render_snapshot_sql("proj.reg", "proj.reg", "snap1", expiration_days=True)
    with pytest.raises(ValueError):
        backup.render_snapshot_sql("proj.reg", "proj.reg", "bad`; DROP TABLE x--")
    with pytest.raises(ValueError):
        backup.render_export_sql("proj.reg", "gs://b/x', format='CSV'); --")
    with pytest.raises(ValueError):
        backup.render_export_sql("proj.reg", "s3://not-gcs/prefix")


def test_rows_json_and_scalar_coercers_sanitize_nonfinite_and_numpy() -> None:
    """P0-13: Nested NaN/Inf/NumPy scalars and blank strings must never poison BQ Write API."""
    payload = {
        "ok": np.float64(1.5),
        "bad_nan": float("nan"),
        "bad_inf": np.float32("inf"),
        "nested": {"good": np.int64(3), "bad": float("-inf")},
        "arr": [1.0, float("nan"), np.float64(2.5)],
    }
    encoded = rows._as_json(payload)
    assert encoded is not None
    parsed = json.loads(encoded)
    assert parsed == {"arr": [1.0, None, 2.5], "nested": {"good": 3}, "ok": 1.5}
    assert rows._as_json("   ") is None
    assert rows._as_int(float("inf")) is None
    assert rows._as_int(True) is None
    assert rows._as_int(42.0) == 42


def test_lifecycle_run_job_merges_telemetry_and_preserves_original_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-11: Double-telemetry failure finalization must never raise RegistryError or mask exc."""
    recorded: list[dict[str, Any]] = []
    monkeypatch.setattr("scale_forecasting.registry.jobs.write_job", lambda *_a, **_kw: None)

    def _fake_update_job(job_id: str, **kwargs: Any) -> None:
        assert not ("job_telemetry" in kwargs and "merge_telemetry" in kwargs)
        recorded.append({"job_id": job_id, **kwargs})
        raise RuntimeError("transient BQ failure during cleanup")

    monkeypatch.setattr("scale_forecasting.registry.jobs.update_job", _fake_update_job)

    with (
        pytest.raises(ValueError, match="original engine crash"),
        lifecycle.run_job("run-1", "ml", 1, settings=_dummy_settings()) as fin,
    ):
        fin.extra["job_telemetry"] = {"existing": 1}
        raise ValueError("original engine crash")

    assert len(recorded) == 1
    assert recorded[0]["status"] == "FAILED"
    assert recorded[0]["job_telemetry"]["existing"] == 1
    assert "failure" in recorded[0]["job_telemetry"]


def test_notebook_acceptance_missing_artifact_is_not_false_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P0-12 & P1-28: Missing GCS artifact must fail (ok=False); bare 'capacity' is not stockout."""
    assert not na.is_capacity_unavailable("ValueError: capacity constraint violated")
    assert na.is_capacity_unavailable("ZONE_RESOURCE_POOL_EXHAUSTED: no capacity")

    spec = na.REGISTRY["00_model_playground"]
    nb_dir = tmp_path / "notebooks"
    nb_dir.mkdir()
    (nb_dir / f"{spec.name}.ipynb").write_bytes(b"{}")

    monkeypatch.setattr(na, "submit_job", lambda **_: "job-missing")
    monkeypatch.setattr(na, "poll_to_terminal", lambda **_: ("JOB_STATE_SUCCEEDED", ""))
    monkeypatch.setattr(
        na, "download_executed", lambda **_: ("gs://out/job-missing/content.ipynb", None)
    )
    results = na.run_acceptance(
        specs=[spec],
        project_id="your-gcp-project-id",
        region="us-central1",
        notebooks_dir=nb_dir,
        template_ids={na.TEMPLATE_MAIN: "tmpl/main"},
        service_account="runner@your-gcp-project-id.iam.gserviceaccount.com",
        gcs_output_uri="gs://out",
        credentials=object(),
        run_label="t",
    )
    assert len(results) == 1
    assert results[0].ok is False
    assert results[0].state == "JOB_STATE_FAILED"


def test_diagnostics_within_fold_rho_fold_id_dedupe_and_rollup_confidence() -> None:
    """P0-8, P0-9, P0-10: Within-fold rho, fold_id dedupe, and configurable rollup confidence."""
    # P0-9: Each fold has perfectly alternating errors (-1, +1, -1, +1) -> within-fold rho < 0;
    # concatenating across folds without boundary isolation would bias rho.
    oof_rows = []
    for fold_id in range(3):
        sign = 1.0 if fold_id % 2 == 0 else -1.0
        for step in range(4):
            err = sign * (1.0 if step % 2 == 0 else -1.0)
            oof_rows.append(
                {
                    "ts_id": "s1",
                    "model_type": "m1",
                    "fold_id": fold_id,
                    "forecast_date": pd.Timestamp("2025-01-01")
                    + pd.Timedelta(days=fold_id * 2 + step),
                    "y_true": 100.0 + err,
                    "yhat": 100.0,
                    "yhat_lower": 90.0,
                    "yhat_upper": 110.0,
                }
            )
    oof_df = pd.DataFrame(oof_rows)
    rho_map = _estimate_oof_error_rho(oof_df)
    assert rho_map[("s1", "m1")] < -0.4

    # P0-8: Overlapping fold_id rows keep the latest fold_id (not arbitrary arrival order).
    anom_oof = pd.DataFrame(
        [
            {
                "ts_id": "s1",
                "model_type": "m1",
                "fold_id": 2,
                "ds": pd.Timestamp("2025-01-05"),
                "y": 100.0,
                "yhat": 100.0,
                "yhat_lower": 95.0,
                "yhat_upper": 105.0,
            },
            {
                "ts_id": "s1",
                "model_type": "m1",
                "fold_id": 1,
                "ds": pd.Timestamp("2025-01-05"),
                "y": 100.0,
                "yhat": 500.0,
                "yhat_lower": 495.0,
                "yhat_upper": 505.0,
            },
        ]
    )
    anoms = compute_anomalies(oof_df=anom_oof)
    assert len(anoms) == 1
    assert float(anoms["yhat"].iloc[0]) == pytest.approx(100.0)

    # Change points with model_name="raw" uses series_df even when oof_df is supplied.
    raw_df = pd.DataFrame(
        {
            "ts_id": ["s1"] * 20,
            "ds": pd.date_range("2025-01-01", periods=20, freq="D"),
            "y": [10.0] * 10 + [50.0] * 10,
        }
    )
    cp = compute_change_points(series_df=raw_df, oof_df=anom_oof, model_name="raw")
    assert cp.empty or set(cp["model_type"].unique()) == {"raw"}

    # P0-10: rollup_time respects confidence_level for reconstructing step sigma.
    preds = pd.DataFrame(
        {
            "ts_id": ["s1"] * 7,
            "model_type": ["m1"] * 7,
            "ds": pd.date_range("2025-01-06", periods=7, freq="D"),
            "yhat": [100.0] * 7,
            "yhat_lower": [80.0] * 7,
            "yhat_upper": [120.0] * 7,
        }
    )
    r80 = rollup_time(preds, freq="W", level=0.80, confidence_level=0.80)
    r95_as_input = rollup_time(preds, freq="W", level=0.80, confidence_level=0.95)
    width_80 = float(r80["yhat_upper"].iloc[0] - r80["yhat_lower"].iloc[0])
    width_95 = float(r95_as_input["yhat_upper"].iloc[0] - r95_as_input["yhat_lower"].iloc[0])
    # Same input +/-20 band interpreted as 95% implies smaller sigma -> narrower 80% rollup band.
    assert width_95 < width_80


def test_holiday_window_handles_nat_and_invalid_country() -> None:
    """P1-15: NaT dates produce 0.0 features cleanly; invalid ISO code raises ConfigError."""
    dates = pd.DatetimeIndex([pd.Timestamp("2025-07-03"), pd.NaT, pd.Timestamp("2025-07-05")])
    feats = build_holiday_window_features(dates, ["2025-07-04"], (3, 2))
    assert math.isfinite(float(feats["pre_holiday_window"][1]))
    assert float(feats["pre_holiday_window"][1]) == 0.0
    assert float(feats["pre_holiday_window"][0]) > 0.0

    with pytest.raises(ConfigError, match="Unknown holiday country code"):
        extract_holiday_day_ordinals(["ZZZ"])


def test_profiling_numeric_and_duration_edge_guards() -> None:
    """P1-18/19/20: Guard bool/inf in numeric helpers and non-positive/inf duration inputs."""
    assert usable(True) is False
    assert usable(1.5) is True
    assert as_optional_int(float("inf")) is None
    assert as_optional_int(True) is None
    assert as_optional_int(7) == 7

    cfg = RunConfig(
        run_name="dur-edge",
        data={"source_table": "synthetic_daily_series"},
        models=["naive_seasonal"],
    )
    est = predict_run_duration(cfg, n_series=0, median_n_obs=-10.0)
    assert est.total_p50_seconds >= 0.0
    assert math.isfinite(est.estimated_usd)

    jobs_df = pd.DataFrame(
        {
            "run_id": ["r1", "r2"],
            "runtime": ["spark", "spark"],
            "hardware": ["cpu", "cpu"],
            "status": ["COMPLETED", "COMPLETED"],
            "provision_seconds": [float("inf"), 60.0],
        }
    )
    meta_df = pd.DataFrame(
        {
            "model_type": ["naive_seasonal", "naive_seasonal"],
            "fit_seconds": [float("inf"), 0.4],
            "n_fits": [4, 4],
        }
    )
    cal = calibrate_duration_from_frames(jobs_df, meta_df)
    assert math.isfinite(cal.model_fit_priors["naive_seasonal"][0])
    assert cal.model_fit_priors["naive_seasonal"][0] == pytest.approx(0.1)


def test_sparse_constraint_builder_matches_dense_matrix() -> None:
    """P0-25: SparseConstraintBuilder emits exact scipy.sparse.csc_matrix without dense blowup."""
    builder = SparseConstraintBuilder(n_vars=4)
    builder.add_row([(0, 1.5), (2, -2.0)], lb=0.0, ub=10.0)
    builder.add_row([(1, 3.0), (3, 4.0)], lb=-np.inf, ub=5.0)
    lc = builder.to_linear_constraint()
    expected = np.array([[1.5, 0.0, -2.0, 0.0], [0.0, 3.0, 0.0, 4.0]])
    np.testing.assert_allclose(lc.A.toarray(), expected)
    np.testing.assert_allclose(lc.lb, [0.0, -np.inf])
    np.testing.assert_allclose(lc.ub, [10.0, 5.0])


def test_reads_short_circuits_empty_filters_and_validates_level() -> None:
    """P1-7/P1-8: Explicit empty filters return [] without querying BQ; invalid level raises."""
    settings = _dummy_settings()
    assert reads.read_predictions("run-1", ts_ids=[], settings=settings) == []
    assert reads.read_oof("run-1", models=[], settings=settings) == []
    assert reads.read_feature_attributions("run-1", ts_ids=[], settings=settings) == []
    with pytest.raises(ValueError, match="level must be 'global' or 'local'"):
        reads.read_feature_attributions("run-1", level="invalid", settings=settings)
