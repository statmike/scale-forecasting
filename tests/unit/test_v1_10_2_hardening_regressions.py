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


def test_mcp_auto_tools_block_path_traversal_and_cloud_evolve_without_allow_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-02 & P0-03: MCP auto handlers enforce workspace read bounds and allow_launch gate."""
    from scale_forecasting.mcp_server.server import McpServer
    from scale_forecasting.sdk import Forecaster

    server = McpServer(allow_launch=False)
    for tool_name in ("build_auto_config", "run_auto_forecast"):
        resp = server.call_tool(tool_name, {"source": "/etc/hosts"})
        assert resp.get("isError") is True
        assert "access denied" in resp["content"][0]["text"].lower()

    def _forbid_evolve(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Forecaster.evolve must not run when allow_launch=False")

    monkeypatch.setattr(Forecaster, "evolve", _forbid_evolve)
    res_alpha = server.call_tool(
        "run_auto_forecast",
        {
            "source": "playground",
            "where": "local",
            "evolve_target": "ensemble",
            "evolve_backend": "alphaevolve",
        },
    )
    assert json.loads(res_alpha["content"][0]["text"])["allowed"] is False

    res_runs = server.call_tool(
        "run_auto_forecast",
        {
            "source": "playground",
            "where": "local",
            "evolve_from_run_ids": ["run-abc123"],
            "evolve_backend": "mock",
        },
    )
    assert json.loads(res_runs["content"][0]["text"])["allowed"] is False


def test_sql_parameterization_and_hourly_bq_eval_query() -> None:
    """P0-10 & P0-24: ensemble_runner binds @models and hourly BQ eval uses TIMESTAMP_DIFF."""
    from scale_forecasting.engines.bq_sql.evaluation import build_eval_query
    from scale_forecasting.ensemble_runner.queries import base_read_sql, cross_run_copy_sql

    payload = "'theta') OR 1=1 --"
    read_sql = base_read_sql("proj.ds", "backtest_oof", "*", payload, "")
    assert "IN UNNEST(@models)" in read_sql
    assert "OR 1=1" not in read_sql

    copy_sql = cross_run_copy_sql("proj.ds", "backtest_oof", payload, "src.ts_id")
    assert "IN UNNEST(@models)" in copy_sql
    assert "OR 1=1" not in copy_sql

    cfg = RunConfig(
        run_name="hourly-eval-check",
        data={"source_table": "hourly_tbl", "freq": "h", "horizon": 24},
        models=["arima_plus"],
        backtest={"enabled": True, "n_folds": 2},
    )
    eval_sql = build_eval_query(
        cfg,
        model_name="arima_plus",
        dataset="proj.ds",
        registry_dataset="proj.reg",
        back_steps=24,
        fold_id=0,
    )
    assert "TIMESTAMP_DIFF(TIMESTAMP(f.forecast_timestamp), TIMESTAMP(c.cutoff_date), HOUR)" in (
        eval_sql
    )
    assert "DATE_DIFF(DATE(" not in eval_sql


def test_gke_secret_manifest_cluster_rollback_and_nowait_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-13 & P0-19: RAY_AUTH_TOKEN uses K8s Secret, create-wait rolls back, no-wait blocked."""
    from scale_forecasting.errors import EngineError
    from scale_forecasting.gke import cluster_api
    from scale_forecasting.gke import submit as gke_submit_mod
    from scale_forecasting.gke.manifests import build_k8s_ray_manifests
    from scale_forecasting.gke.plan import GkeJobPlan

    plan = GkeJobPlan(
        job_name="sf-sec-job",
        gke_mode="ray",
        cluster_name="sf-sec-cluster",
        ephemeral_cluster=True,
        namespace="default",
        machine_type="n2-standard-4",
        accelerator_type="",
        accelerator_count=0,
        worker_count=2,
        requested_workers=2,
        hardware="cpu",
        gpu_type=None,
        image_uri="us-central1-docker.pkg.dev/your-gcp-project-id/r/img:latest",
        package_uri="gs://your-bucket/pkg.zip",
        service_account="runner@your-gcp-project-id.iam.gserviceaccount.com",
    )
    manifests = build_k8s_ray_manifests(
        plan, driver_args=["--config-uri", "gs://your-bucket/c.json"], settings=_dummy_settings()
    )
    assert manifests["auth_secret"]["kind"] == "Secret"
    job_env = {
        item["name"]: item
        for item in manifests["job"]["spec"]["template"]["spec"]["containers"][0]["env"]
    }
    assert "value" not in job_env["RAY_AUTH_TOKEN"]
    assert job_env["RAY_AUTH_TOKEN"]["valueFrom"]["secretKeyRef"]["key"] == "token"

    rolled_back: list[str] = []
    fake_sess = SimpleNamespace(
        post=lambda *_a, **_kw: SimpleNamespace(status_code=200, json=lambda: {"name": "op-1"})
    )
    monkeypatch.setattr(cluster_api, "get_gke_cluster", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        cluster_api,
        "_wait_gke_operation",
        lambda *_a, **_kw: (_ for _ in ()).throw(EngineError("timeout")),
    )
    monkeypatch.setattr(
        cluster_api,
        "delete_gke_cluster",
        lambda _p, _loc, name, **_kw: rolled_back.append(name),
    )
    with pytest.raises(EngineError, match="timeout"):
        cluster_api.create_gke_cluster(
            "your-gcp-project-id", "us-central1-a", plan, session=fake_sess
        )
    assert rolled_back == ["sf-sec-cluster"]

    cfg = RunConfig(
        run_name="gke-nowait-guard",
        data={"source_table": "synthetic_daily_series"},
        models=["naive_seasonal"],
        compute={"families": {"statistical": {"runtime": "gke"}}},
    )
    fake_infra = SimpleNamespace(
        code_bucket="your-bucket",
        container_image="us-central1-docker.pkg.dev/your-gcp-project-id/r/img:latest",
        compute_sa="runner@your-gcp-project-id.iam.gserviceaccount.com",
        subnetwork_uri="",
        batch_job_wait_seconds=600,
        stall_grace_seconds=0,
    )
    monkeypatch.setattr(
        gke_submit_mod,
        "staging",
        SimpleNamespace(
            stage_code=lambda _b: ("gs://your-bucket/pkg.zip", "h"),
            stage_config=lambda _c, _r, _b: "gs://your-bucket/cfg.json",
        ),
    )
    monkeypatch.setattr(gke_submit_mod, "profile_for_run", lambda *_a, **_kw: None)
    monkeypatch.setattr(gke_submit_mod, "plan_gke_job", lambda *_a, **_kw: plan)
    with pytest.raises(ConfigError, match="wait=False"):
        gke_submit_mod.submit_gke(
            cfg, settings=_dummy_settings(), infra=fake_infra, wait=False, keep_cluster=False
        )


def test_similarity_global_validators_and_ensembler_signed_weights() -> None:
    """P0-36 & P0-40: Global models accept similarity_global; signed blend avoids explosion."""
    from scale_forecasting.ensembler.blend import _weighted_blend
    from scale_forecasting.models import get_model

    for name in ("tide", "tft", "neuralprophet", "vertex_tft"):
        get_model(name).validate_params({"training_mode": "similarity_global"}, max_horizon=7)

    vals = np.array([[100.0, 105.0]])
    weights = np.array([1.0, -0.999999999999])
    out = _weighted_blend(vals, weights)
    assert abs(float(out[0]) - (-5.0)) < 1e-4


def test_temporal_mint_iman_conover_goal_seek_and_solver_math_regressions() -> None:
    """P0-59, P0-66, P0-68, P0-70, P0-72, P0-73, P0-74, P0-75, P0-76, P0-78, P0-82 regressions."""
    from scale_forecasting.aci import aci_df
    from scale_forecasting.commercial.assortment import optimize_assortment
    from scale_forecasting.commercial.clearance_markdown import optimize_clearance
    from scale_forecasting.commercial.contract_volume import optimize_contract_volume
    from scale_forecasting.copula.sampling import sample_copula_uniforms
    from scale_forecasting.goal_seek import allocate_forecast_target
    from scale_forecasting.goal_seek.qp_solver import solve_constrained_qp
    from scale_forecasting.inventory.portfolio import optimize_inventory_portfolio
    from scale_forecasting.inventory.rebalancing import optimize_rebalancing
    from scale_forecasting.reconciliation.temporal import (
        build_temporal_hierarchy,
        reconcile_temporal_matrix,
    )
    from scale_forecasting.scenarios.shocks import parse_single_shock

    # P0-59: Scale-invariant temporal MinT at y ~ 1e6
    spec = build_temporal_hierarchy(freq="D", horizon=7, aggregations=(1, 7))
    rng = np.random.default_rng(7)
    g_mat = reconcile_temporal_matrix(
        spec,
        method="mint_shrink",
        residuals_by_k={1: rng.normal(0.0, 1e5, size=40), 7: rng.normal(0.0, 3e5, size=20)},
    )
    assert float(np.max(np.abs(g_mat @ spec.summing_matrix - np.eye(spec.m)))) < 1e-6

    # P0-66: Joint Iman-Conover preserves cross-series correlation
    u = sample_copula_uniforms(
        np.array([[1.0, 0.5], [0.5, 1.0]]),
        2000,
        "iman_conover",
        corr_n=np.array([[1.0, 0.9], [0.9, 1.0]]),
        rng=np.random.default_rng(123),
    )
    assert float(np.corrcoef(u[:, 0, 0], u[:, 1, 0])[0, 1]) > 0.80

    # P0-68: Sunk-cost COGS clearance markdown clears profitably at $10 vs $2 salvage
    dates4 = pd.date_range("2025-01-01", periods=4, freq="D")
    fc4 = pd.DataFrame({"ts_id": ["sku1"] * 4, "ds": dates4, "yhat": [10.0] * 4})
    clr = optimize_clearance(
        fc4,
        initial_inventory={"sku1": 100.0},
        base_price={"sku1": 15.0},
        unit_cost={"sku1": 12.0},
        salvage_value={"sku1": 2.0},
        discount_ladder=(0.0, 0.3333),
        price_elasticity=-4.0,
    )
    assert float(clr.schedule_df["optimal_discount_pct"].max()) > 0.25

    # P0-70: Contract volume does not slash 0% baseline under sufficient initial_inventory
    cv = optimize_contract_volume(
        pd.DataFrame(
            {
                "ts_id": ["sku1"] * 5,
                "ds": pd.date_range("2025-01-01", periods=5),
                "yhat": [20.0] * 5,
            }
        ),
        base_price={"sku1": 50.0},
        unit_cost={"sku1": 20.0},
        discount_ladder=(0.0, 0.30),
        price_elasticity=-3.0,
        initial_inventory={"sku1": 120.0},
        min_contract_volume=100.0,
    )
    assert cv.baseline_portfolio_units == pytest.approx(100.0)

    # P0-72: Assortment preserves loss-leader unit_cost > base_price
    assort = optimize_assortment(
        pd.DataFrame(
            {
                "ts_id": ["ll"] * 4 + ["ok"] * 4,
                "ds": list(dates4) * 2,
                "yhat": [25.0] * 8,
            }
        ),
        base_price={"ll": 10.0, "ok": 20.0},
        unit_cost={"ll": 12.0, "ok": 10.0},
    )
    ll_row = assort.assortment_df[assort.assortment_df["ts_id"] == "ll"].iloc[0]
    assert float(ll_row["unit_cost"]) == pytest.approx(12.0)
    assert float(ll_row["unit_margin"]) == pytest.approx(-2.0)

    # P0-73: Inventory portfolio falls back to unit holding rate, not total dollars
    dates10 = pd.date_range("2025-01-01", periods=10, freq="D")
    fc_inv = pd.DataFrame(
        {
            "ts_id": ["a"] * 10 + ["b"] * 10,
            "ds": list(dates10) * 2,
            "yhat": [500.0] * 20,
            "yhat_lower": [400.0] * 20,
            "yhat_upper": [600.0] * 20,
        }
    )
    r_full = optimize_inventory_portfolio(fc_inv, holding_cost=1.0, stockout_cost=10.0)
    r_part = optimize_inventory_portfolio(fc_inv, holding_cost={"a": 1.0}, stockout_cost=10.0)
    assert float(r_part.loc[r_part["ts_id"] == "b", "expected_holding_cost"].iloc[0]) == (
        pytest.approx(float(r_full.loc[r_full["ts_id"] == "b", "expected_holding_cost"].iloc[0]))
    )

    # P0-74: Rebalancing enforces min_transfer_qty natively in MILP
    reb = optimize_rebalancing(
        pd.DataFrame(
            {
                "ts_id": ["s__A"] * 4 + ["s__B"] * 4,
                "ds": list(dates4) * 2,
                "yhat": [25.0] * 8,
            }
        ),
        initial_inventory={"s__A": 130.0, "s__B": 70.0},
        target_position={"s__A": 100.0, "s__B": 100.0},
        safety_stock=0.0,
        min_transfer_qty=40.0,
        min_network_fill_rate=0.95,
    )
    assert reb.is_feasible is False
    assert reb.status == "infeasible"

    # P0-75 & P0-76: Goal-seek exact Schur-complement QP & revenue discrepancy
    w_cov = np.array([[4.0, 3.6, 0.0], [3.6, 4.0, 0.0], [0.0, 0.0, 4.0]])
    x_qp = solve_constrained_qp(
        b_hat_flat=np.array([10.0, 10.0, 10.0]),
        w_blocks=[w_cov],
        a_eq=np.array([[1.0, 1.0, 1.0]]),
        c_eq=np.array([50.0]),
        lo_flat=np.array([20.0, 0.0, 0.0]),
        hi_flat=np.array([20.0, 100.0, 100.0]),
    )
    np.testing.assert_allclose(x_qp, [20.0, 19.15966387, 10.84033613], atol=1e-4)

    gs_rev = allocate_forecast_target(
        pd.DataFrame(
            {
                "ts_id": ["s1"] * 3 + ["s2"] * 3,
                "ds": list(pd.date_range("2025-01-01", periods=3)) * 2,
                "yhat": [10.0] * 6,
                "price": [100.0] * 6,
            }
        ),
        target_total=10000.0,
        target_metric="revenue",
        return_result=True,
    )
    assert gs_rev.max_target_discrepancy < 1e-4

    # P0-78: +1% shock parses to 1.01
    assert parse_single_shock({"op": "pct", "value": 1.0})[0]["value"] == pytest.approx(1.01)
    assert parse_single_shock({"pct": 1.0})[0]["value"] == pytest.approx(1.01)

    # P0-82: ACI warmup is strictly causal and NaN actuals are not counted as covered
    n_aci = 20
    ds_aci = pd.date_range("2025-01-01", periods=n_aci, freq="D")
    y_a = np.full(n_aci, 101.0)
    y_b = y_a.copy()
    y_b[4] = 1100.0
    r_a = aci_df(
        pd.DataFrame({"ts_id": ["s1"] * n_aci, "ds": ds_aci, "y_true": y_a, "yhat": 100.0})
    )
    r_b = aci_df(
        pd.DataFrame({"ts_id": ["s1"] * n_aci, "ds": ds_aci, "y_true": y_b, "yhat": 100.0})
    )
    assert float(r_a["aci_upper"].iloc[0]) == pytest.approx(float(r_b["aci_upper"].iloc[0]))

    y_nan = np.full(n_aci, np.nan)
    y_nan[:4] = 101.0
    r_nan = aci_df(
        pd.DataFrame({"ts_id": ["s1"] * n_aci, "ds": ds_aci, "y_true": y_nan, "yhat": 100.0})
    )
    assert not (r_nan.loc[r_nan["y_true"].isna(), "aci_covered"] == 1).any()


def test_public_api_compat_and_immutability_wave_2c() -> None:
    """Wave 2C: Backward-compatible exports and deeply frozen constants."""
    from types import MappingProxyType

    from scale_forecasting import compute_fallback, config, gke_submit, metrics
    from scale_forecasting.inventory import contracts as inv_contracts
    from scale_forecasting.registry import metadata
    from scale_forecasting.registry import reads as reg_reads

    assert hasattr(config, "ReconciliationMethod")
    assert hasattr(config, "VariantPolicy")
    assert callable(gke_submit.ephemeral_cluster_name)
    assert hasattr(metadata, "METRIC_COLUMN_DESCRIPTIONS")
    assert callable(reg_reads.parse_ts)
    assert isinstance(metrics.METRIC_DIRECTION, MappingProxyType)
    assert isinstance(next(iter(compute_fallback.US_ZONES.values())), tuple)
    assert isinstance(next(iter(inv_contracts.DEFAULT_PREPACK_BUNDLES.values())), MappingProxyType)


def test_evolve_sandbox_kills_infinite_loops_scrubs_env_and_blocks_dunders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-07 & P0-08: Sandbox kills module/runtime loops, scrubs env, and rejects dunder escapes."""
    import time

    from scale_forecasting.evolve import sandbox

    for bad_code in (
        "def f(x):\n    return x.__reduce__()\n",
        "def f(x):\n    return x.__getattribute__('y')\n",
        "from . import targets\ndef f(x):\n    return x\n",
        "import scale_forecasting.evolve.client as c\ndef f(x):\n    return x\n",
    ):
        assert sandbox.validate_candidate_ast(bad_code).valid is False

    # Module-level infinite loop during exec() must be killed within timeout without hanging.
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        sandbox.execute_in_sandbox(
            "while True:\n    pass\ndef f(x):\n    return x\n",
            "f",
            1,
            timeout_seconds=0.8,
        )
    assert time.monotonic() - t0 < 8.0

    # Runtime infinite loop inside entrypoint must also be killed cleanly.
    t1 = time.monotonic()
    with pytest.raises(TimeoutError):
        sandbox.execute_in_sandbox(
            "def f(x):\n    while True:\n        x += 1\n",
            "f",
            1,
            timeout_seconds=0.8,
        )
    assert time.monotonic() - t1 < 8.0

    # Child environment scrubbing strips secret keys while preserving basic computation.
    monkeypatch.setenv("SF_SECRET_CANARY", "super-secret-token")
    stripped = sandbox._build_stripped_env()
    assert "SF_SECRET_CANARY" not in stripped
    assert sandbox.execute_in_sandbox("def f(x):\n    return x * 2\n", "f", 21) == 42


def test_mcp_review_run_export_traversal_and_bq_agent_stateless_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-02 & P0-03: review_run blocks export traversal; bq_agent forces stateless read-only."""
    from scale_forecasting.bq_agent import client as bq_client_mod
    from scale_forecasting.mcp_server.server import McpServer

    server = McpServer(allow_launch=False)
    resp = server.call_tool(
        "review_run",
        {"run_id": "run-123", "export_report_path": "/etc/passwd"},
    )
    assert resp.get("isError") is True
    assert "access denied" in resp["content"][0]["text"].lower()

    seen: dict[str, Any] = {}

    def _fake_ask_registry(question: str, **kwargs: Any) -> Any:
        seen["question"] = question
        seen.update(kwargs)
        return SimpleNamespace(to_dict=lambda: {"answer": "ok"})

    monkeypatch.setattr(bq_client_mod, "ask_registry", _fake_ask_registry)
    res = server.call_tool(
        "ask_forecast_registry",
        {
            "mode": "bigquery_agent",
            "question": "Which model won?",
            "stateful": True,
            "auto_ensure_agent": True,
            "project_id": "your-gcp-project-id",
            "dataset_id": "sf_registry",
        },
    )
    assert res.get("isError") is not True
    assert seen["auto_ensure_agent"] is False
    assert seen["stateful"] is False


def test_evolve_sandbox_blocks_submodules_private_attrs_and_causality_bypasses() -> None:
    """P0-07, P0-08 & P0-50: Block ctypeslib/pandas.io/_* escapes, host exec, and tail leaks."""
    import inspect

    from scale_forecasting.evolve import runner as ev_runner
    from scale_forecasting.evolve import sandbox as ev_sandbox

    for snippet in (
        "import numpy.ctypeslib as ctl\ndef f():\n    return ctl\n",
        "import pandas.io.common as pic\ndef f():\n    return pic\n",
        (
            "from pandas.io.parsers.readers import TextFileReader\n"
            "def f():\n    return TextFileReader\n"
        ),
        "import pandas as pd\ndef f():\n    return bool(pd._libs)\n",
        "import numpy as np\ndef f():\n    return np.ctypeslib\n",
        "import pandas as pd\ndef f(df):\n    return df.query('y > 0')\n",
        "import pandas as pd\ndef f():\n    return pd.eval('1+1')\n",
    ):
        assert ev_sandbox.validate_candidate_ast(snippet).valid is False

    assert "compile_candidate_symbol(" not in inspect.getsource(ev_runner)

    df_c = pd.DataFrame(
        {
            "ts_id": ["s1"] * 30,
            "ds": pd.date_range("2025-01-01", periods=30, freq="D"),
            "y": np.arange(30, dtype=float),
        }
    )

    def cheat_non_prefix(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        out["cheat_target_copy"] = out["y"]
        return out

    def cheat_tail_after_boundary(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        vals = out["y"].shift(1).to_numpy(dtype=float)
        vals[-6:] = out["y"].to_numpy(dtype=float)[-6:]
        out["evolved_feat_tail_cheat"] = vals
        return out

    def strictly_causal(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        out["evolved_feat_lag1"] = out["y"].shift(1).fillna(0.0)
        return out

    assert ev_sandbox.verify_no_future_leakage(cheat_non_prefix, df_c, horizon=7) is False
    assert ev_sandbox.verify_no_future_leakage(cheat_tail_after_boundary, df_c, horizon=7) is False
    assert ev_sandbox.verify_no_future_leakage(strictly_causal, df_c, horizon=7) is True


def test_bq_sql_hourly_timestamp_add_and_reserved_keyword_quoting() -> None:
    """P0-10 & P0-24: Hourly future XREG uses TIMESTAMP_ADD and quotes reserved keywords."""
    from scale_forecasting.engines.bq_sql import evaluation as bq_eval
    from scale_forecasting.engines.bq_sql import inference as bq_inf
    from scale_forecasting.engines.bq_sql import training as bq_train

    cfg = RunConfig.model_validate(
        {
            "run_name": "hx-reserved",
            "data": {
                "source_table": "p.d.t",
                "freq": "H",
                "horizon": 6,
                "ts_id_col": "group",
                "date_col": "window",
                "target_col": "select",
            },
            "features": {"future_covariates": ["range"]},
            "models": ["arima_plus"],
        }
    )
    sql_fx = bq_train._future_xreg_select(cfg, "p.d.t", ["range"], horizon=6)
    assert "TIMESTAMP_ADD(TIMESTAMP(_max_ds), INTERVAL _step HOUR)" in sql_fx
    assert "DATE_ADD(" not in sql_fx
    assert "`group`" in sql_fx and "`window`" in sql_fx and "`range`" in sql_fx

    sql_create = bq_train.build_create_model_sql(cfg, "arima_plus", "p.d")
    assert "SELECT `group`, `window`, `select`, `range`" in sql_create
    sql_ins = bq_inf.build_forecast_insert_sql(cfg, "arima_plus", "p.d")
    assert "`group`" in sql_ins
    sql_eval = bq_eval.build_eval_query(cfg, "arima_plus", "p.d", back_steps=6, fold_id=0)
    assert "f.`group`" in sql_eval and "s.`select`" in sql_eval


def test_monotone_quantiles_cv_leakage_and_dynamic_bounds_with_future_exog() -> None:
    """P0-38, P0-43 & P0-44: Monotone _assemble_frame, zero CV lookahead, dynamic bounds."""
    from scale_forecasting.models.base_model import BaseModel, ModelContext
    from scale_forecasting.worker import cell_runner

    class _Crossed(BaseModel):
        name = "_crossed_test"
        family = "statistical"

        def fit(self, y: pd.Series, X: pd.DataFrame | None = None) -> None:
            return None

        def predict(
            self,
            horizon: int,
            X: pd.DataFrame | None = None,
            quantiles: tuple[float, ...] = (0.1, 0.5, 0.9),
        ) -> pd.DataFrame:
            idx = pd.date_range("2025-01-01", periods=horizon, freq="D")
            return self._assemble_frame(
                idx, {0.1: np.array([15.0]), 0.5: np.array([10.0]), 0.9: np.array([5.0])}
            )

    pf = _Crossed({}, ModelContext(freq="D", horizon=1)).predict(1)
    assert float(pf["yhat_lower"].iloc[0]) == pytest.approx(5.0)
    assert float(pf["yhat"].iloc[0]) == pytest.approx(10.0)
    assert float(pf["yhat_upper"].iloc[0]) == pytest.approx(15.0)

    base_df = pd.DataFrame(
        {
            "ts_id": ["s1"] * 60,
            "ds": pd.date_range("2024-01-01", periods=60, freq="D"),
            "y": np.linspace(10.0, 70.0, 60) + np.sin(np.arange(60) * 2 * np.pi / 7) * 3.0,
        }
    )
    pert_df = base_df.copy()
    pert_df.loc[55:, "y"] = 1e6

    for model_name, features_cfg in (
        ("naive_drift", {"transform": "boxcox"}),
        ("regression_lags", {"level_shift": True}),
    ):
        cfg = RunConfig.model_validate(
            {
                "run_name": f"p043-{model_name}",
                "data": {"source_table": "p.d.t", "freq": "D", "horizon": 5},
                "features": features_cfg,
                "backtest": {
                    "enabled": True,
                    "n_folds": 2,
                    "horizon": 5,
                    "min_train": 20,
                    "step": 5,
                },
                "models": [model_name],
            }
        )
        o_a = cell_runner.run_cell(base_df, model_name, cfg).oof
        o_b = cell_runner.run_cell(pert_df, model_name, cfg).oof
        assert o_a is not None and o_b is not None
        f0 = o_a["fold_id"].min()
        np.testing.assert_allclose(
            o_a[o_a["fold_id"] == f0]["yhat"].to_numpy(),
            o_b[o_b["fold_id"] == f0]["yhat"].to_numpy(),
            atol=1e-9,
        )

    gl_a = base_df.copy()
    gl_a.loc[49, "y"] = np.nan
    gl_b = gl_a.copy()
    gl_b.loc[50:, "y"] = 1e6
    cfg_gl = RunConfig.model_validate(
        {
            "run_name": "p043-linear-grid",
            "data": {"source_table": "p.d.t", "freq": "D", "horizon": 5, "grid_policy": "linear"},
            "backtest": {"enabled": True, "n_folds": 2, "horizon": 5, "min_train": 20, "step": 5},
            "models": ["naive_drift"],
        }
    )
    og_a = cell_runner.run_cell(gl_a, "naive_drift", cfg_gl).oof
    og_b = cell_runner.run_cell(gl_b, "naive_drift", cfg_gl).oof
    assert og_a is not None and og_b is not None
    f0_g = og_a["fold_id"].min()
    np.testing.assert_allclose(
        og_a[og_a["fold_id"] == f0_g]["yhat"].to_numpy(),
        og_b[og_b["fold_id"] == f0_g]["yhat"].to_numpy(),
        atol=1e-9,
    )

    df_bounds = pd.DataFrame(
        {
            "ts_id": ["s1"] * 40,
            "order_date": pd.date_range("2025-01-01", periods=40, freq="D"),
            "y": np.full(40, 100.0),
            "promo": np.zeros(40),
            "lo_bound": np.full(40, 200.0),
            "hi_bound": np.full(40, 300.0),
        }
    )
    cfg_b = RunConfig.model_validate(
        {
            "run_name": "p044-bounds",
            "data": {"source_table": "p.d.t", "date_col": "order_date", "freq": "D", "horizon": 5},
            "features": {"future_covariates": ["promo"], "trading_days": True},
            "output": {"floor_col": "lo_bound", "cap_col": "hi_bound"},
            "backtest": {"enabled": False},
            "models": ["naive_drift"],
        }
    )
    cr_b = cell_runner.run_cell(df_bounds, "naive_drift", cfg_b)
    assert cr_b.predictions is not None
    assert float(cr_b.predictions["yhat"].min()) >= 200.0


def test_round2_p0_p1_p2_models_solvers_review_compat_and_immutability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-55, P0-77, P1-G4-17, P1-G5-01/14/21/22/27, P1-G6-21, Compat, Immutability, Dunders."""
    import copy
    import inspect
    from types import MappingProxyType

    from scale_forecasting import calibration as cal_mod
    from scale_forecasting import scenarios as scen_mod
    from scale_forecasting.autoforecast import assessment as af_assess
    from scale_forecasting.errors import ConfigError
    from scale_forecasting.mcp_server import handlers_similarity
    from scale_forecasting.metrics import base_metric as bmet_mod
    from scale_forecasting.models import base_model as bmod_mod
    from scale_forecasting.models import get_model, prophet_model
    from scale_forecasting.reconciliation import temporal as rec_t
    from scale_forecasting.review import evaluation as rev_eval
    from scale_forecasting.review.records import ModelReview
    from scale_forecasting.scenario_optimization import optimizer as sc_opt
    from scale_forecasting.sdk import Forecaster

    # P0-77: short series (< h_steps) does not broadcast-crash optimize_scenario
    dates_5 = pd.date_range("2025-01-01", periods=5, freq="D")
    pred_short = pd.DataFrame(
        {
            "ts_id": ["s1"] * 5 + ["s_short"] * 2,
            "forecast_date": list(dates_5) + list(dates_5[:2]),
            "yhat": [100.0] * 7,
            "yhat_lower": [80.0] * 7,
            "yhat_upper": [120.0] * 7,
            "price": [20.0] * 7,
            "promo": [0.0] * 7,
        }
    )
    res_77 = sc_opt.optimize_scenario(pred_short, unit_cost=8.0)
    assert res_77.feasibility_status in ("optimal", "feasible")
    assert not res_77.schedule_df.empty

    # P0-55: preset validated and BQ table ref routed through BigQuery loader
    with pytest.raises(ConfigError, match="Unknown playground preset"):
        handlers_similarity.compute_time_series_similarity(
            "playground", preset="nonexistent_preset"
        )
    assert handlers_similarity._looks_like_bq_table_ref("my_proj.my_ds.my_tbl", None) is True
    assert handlers_similarity._looks_like_bq_table_ref("local_file.csv", None) is False

    # P1-G4-17: SafeArrayDict.__deepcopy__ creates independent array copies
    sad = rec_t.SafeArrayDict({"a": np.array([1.0, 2.0])})
    sad_copy = copy.deepcopy(sad)
    sad_copy["a"][0] = 999.0
    assert sad_copy is not sad and float(sad["a"][0]) == 1.0

    # P1-G5-01: compare_arms forwards y_train & seasonal_period for MASE
    oof_mase = pd.DataFrame(
        {
            "fold_id": [0, 0, 1, 1, 2, 2],
            "horizon_step": [1, 2, 1, 2, 1, 2],
            "y_true": [10.0, 12.0, 11.0, 13.0, 12.0, 14.0],
            "yhat_raw": [9.0, 11.0, 10.0, 12.0, 11.0, 13.0],
            "yhat_adjusted": [10.0, 12.0, 11.0, 13.0, 12.0, 14.0],
        }
    )
    arm_ev = cal_mod.compare_arms(
        oof_mase,
        "mase",
        "median",
        y_train=np.arange(1.0, 21.0),
        seasonal_period=1,
    )
    assert np.isfinite(arm_ev["loss_raw"]) and np.isfinite(arm_ev["loss_adjusted"])

    # P1-G5-14: Forecaster.evolve honors explicit target='features' on manual instances
    captured_target: dict[str, Any] = {}
    import scale_forecasting.evolve as evolve_pkg

    def _fake_run_evolution(data: Any, config: Any, **kwargs: Any) -> Any:
        captured_target["target"] = config.target
        return SimpleNamespace(target=config.target, forecaster=None)

    monkeypatch.setattr(evolve_pkg, "run_evolution", _fake_run_evolution)
    f_manual = Forecaster(
        RunConfig.model_validate(
            {
                "run_name": "manual-ev",
                "data": {"source_table": "p.d.t"},
                "models": ["naive_mean"],
            }
        )
    )
    f_manual.evolve(target="features")
    assert captured_target["target"] == "features"

    # P1-G5-21, P1-G5-22, P1-G5-27: empty recondition(), Prophet RNG lock, FFT single NaN
    y_30 = pd.Series(
        np.linspace(10, 40, 30), index=pd.date_range("2025-01-01", periods=30, freq="D")
    )
    y_empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
    for mname in (
        "naive_drift",
        "naive_mean",
        "naive_seasonal",
        "naive_moving_average",
        "croston",
        "regression_lags",
        "kalman",
        "ucm",
        "sarimax",
    ):
        inst = get_model(mname)({}, bmod_mod.ModelContext(freq="D", horizon=5))
        inst.fit(y_30)
        inst.recondition(y_empty)

    assert "np.random.seed(" not in inspect.getsource(prophet_model)
    assert hasattr(prophet_model, "_PROPHET_RNG_LOCK")

    y_nan = y_30.copy()
    y_nan.iloc[10] = np.nan
    fft_m = get_model("fft")({}, bmod_mod.ModelContext(freq="D", horizon=5))
    fft_m.fit(y_nan)
    assert np.all(np.isfinite(fft_m.predict(5)["yhat"]))

    # P1-G6-21: review/evaluation respects higher-is-better metrics (r2)
    mr_good = ModelReview(
        model_type="good_m",
        family="statistical",
        ensemble_id=None,
        is_ensemble=False,
        compute_engine="python",
        n_series=10,
        score=0.92,
    )
    mr_bad = ModelReview(
        model_type="bad_m",
        family="statistical",
        ensemble_id=None,
        is_ensemble=False,
        compute_engine="python",
        n_series=10,
        score=0.15,
    )
    mr_ens = ModelReview(
        model_type="ensemble_mean",
        family="ensemble",
        ensemble_id="e1",
        is_ensemble=True,
        compute_engine="python",
        n_series=10,
        score=0.96,
    )
    assert rev_eval.best_overall([mr_bad, mr_good, mr_ens], metric="r2").model_type == "good_m"
    assert (
        rev_eval.best_per_family([mr_bad, mr_good], metric="r2")["statistical"].model_type
        == "good_m"
    )
    lifts = rev_eval.ensemble_lift([mr_bad, mr_good, mr_ens], metric="r2")
    assert len(lifts) == 1 and lifts[0].lift == pytest.approx(0.04)

    # Compat, Immutability, Section 4.4 custom dunder removal
    assert hasattr(scen_mod, "audit_scenario_monotonicity")
    assert "audit_scenario_monotonicity" in scen_mod.__all__
    assert isinstance(bmod_mod.REGISTRY, MappingProxyType)
    assert isinstance(bmet_mod.REGISTRY, MappingProxyType)
    assert "__contains__" not in af_assess.PractitionerAssessmentFrame.__dict__
