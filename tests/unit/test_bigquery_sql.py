"""Tests for the BigQuery-native SQL builders (`engines.bigquery_sql`).

Pure-string assertions on the rendered CREATE MODEL / forecast INSERT / eval / history SQL plus a
full-script snapshot. No GCP — the ``run`` engine path is exercised live by the ``@gcp`` smoke test.
Covers: model-type routing, the one-statement-all-series id column, ARIMA vs TimesFM shape,
output-column aliasing, custom-holiday CTE presence/absence + name sanitization, the deterministic
series_limit subset, and ``@run_id`` binding for the written run_id column.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import pytest

from scale_forecasting.backtest import make_folds
from scale_forecasting.config import RunConfig
from scale_forecasting.engines.bigquery_names import model_ref
from scale_forecasting.engines.bigquery_sql import (
    bqml_options,
    build_create_model_sql,
    build_custom_holiday_cte,
    build_eval_query,
    build_fold_create_statements,
    build_fold_drop_statements,
    build_forecast_insert_sql,
    build_history_query,
    build_series_ids_query,
    build_setup_statements,
    fold_plan,
    render_setup_sql,
)

SNAPSHOT = Path(__file__).parent / "snapshots" / "bigquery_native.sql"

_DS = "proj.scale_forecasting"


def _cfg(
    models: list[str],
    *,
    holidays: list[str] | None = None,
    exog: list[str] | None = None,
    series_limit: int | None = 100,
    freq: str = "D",
) -> RunConfig:
    over: dict[str, Any] = {
        "run_name": "bq test",
        "data": {
            "source_table": "source_series_native",
            "series_limit": series_limit,
            "freq": freq,
        },
        "models": models,
        "features": {"holidays": holidays or [], "exog": exog or []},
    }
    return RunConfig(**over)


# --- CREATE MODEL --------------------------------------------------------------


def test_create_model_arima_plus_options_and_id_col() -> None:
    sql = build_create_model_sql(_cfg(["arima_plus"]), "arima_plus", _DS)
    assert "CREATE OR REPLACE MODEL" in sql
    assert "model_type = 'ARIMA_PLUS'" in sql
    # The one-statement-all-series lever: a time_series_id_col trains every series at once.
    assert "time_series_id_col = 'ts_id'" in sql
    assert "time_series_data_col = 'y'" in sql
    assert "horizon = 28" in sql
    assert "data_frequency = 'DAILY'" in sql


def test_create_model_final_trains_on_all_history() -> None:
    # The final (true-future) model trains on ALL history — no held-out cutoff — so
    # its ML.FORECAST(horizon) lands beyond MAX(ds), parity with the Spark final fit.
    sql = build_create_model_sql(_cfg(["arima_plus"], series_limit=None), "arima_plus", _DS)
    assert "DATE_SUB(MAX(ds)" not in sql
    assert "ds <=" not in sql
    assert "WHERE" not in sql  # no date bound, no series filter → no WHERE at all


def test_create_model_backtest_fold_trains_pre_cutoff() -> None:
    # A backtest fold trains on ds <= cutoff (MAX(ds) - back_steps) into a fold-suffixed object.
    cfg = _cfg(["arima_plus"], series_limit=None)
    sql = build_create_model_sql(cfg, "arima_plus", _DS, back_steps=28, fold_id=0)
    assert "`ds` <= (SELECT DATE_SUB(MAX(`ds`), INTERVAL 28 DAY)" in sql
    # Fold-suffixed model object so folds + the final model never clobber each other.
    assert "_f0`" in sql


def test_create_model_sliding_fold_has_fixed_window() -> None:
    # scheme='sliding' adds a lower bound so the training window is fixed-width (min_train).
    cfg = RunConfig(
        run_name="bq test",
        data={"source_table": "src", "series_limit": None},
        models=["arima_plus"],
        backtest={
            "enabled": True,
            "scheme": "sliding",
            "min_train": 180,
            "horizon": 28,
            "step": 28,
        },
    )
    sql = build_create_model_sql(cfg, "arima_plus", _DS, back_steps=28, fold_id=0)
    assert "`ds` <= (SELECT DATE_SUB(MAX(`ds`), INTERVAL 28 DAY)" in sql
    # lower bound = cutoff - min_train = MAX(ds) - (28 + 180)
    assert "`ds` > (SELECT DATE_SUB(MAX(`ds`), INTERVAL 208 DAY)" in sql


def test_create_model_name_embeds_run_id_and_is_sanitized() -> None:
    cfg = _cfg(["arima_plus"])
    sql = build_create_model_sql(cfg, "arima_plus", _DS)
    # Model object name embeds the config-pinned run_id, hyphens folded to underscores.
    assert "`proj.scale_forecasting.sf_model_arima_plus_" in sql
    assert "-" not in sql.split("sf_model_arima_plus_")[1].split("`")[0]


# --- custom holidays -----------------------------------------------------------


def test_custom_holiday_cte_present_when_configured() -> None:
    cte = build_custom_holiday_cte(_cfg(["arima_plus"], holidays=["US"]))
    assert cte.startswith("custom_holiday AS (")
    assert "UNNEST([" in cte
    assert "AS region" in cte and "AS holiday_name" in cte and "AS primary_date" in cte
    assert "preholiday_days" in cte and "postholiday_days" in cte


def test_custom_holiday_names_are_valid_identifiers() -> None:
    cte = build_custom_holiday_cte(_cfg(["arima_plus"], holidays=["US"]))
    # Every holiday_name literal must be space-free (valid column name for ML.EXPLAIN_FORECAST).
    import re

    for name in re.findall(r"'([^']*)' AS holiday_name", cte):
        assert " " not in name and name


def test_custom_holiday_cte_absent_without_holidays() -> None:
    assert build_custom_holiday_cte(_cfg(["arima_plus"], holidays=[])) == ""
    # And the CREATE MODEL then uses the plain training query, no named subqueries.
    sql = build_create_model_sql(_cfg(["arima_plus"], holidays=[]), "arima_plus", _DS)
    assert "custom_holiday" not in sql
    assert "training_data AS" not in sql


# --- forecast INSERT -----------------------------------------------------------


def test_forecast_insert_aliases_and_engine_literal() -> None:
    sql = build_forecast_insert_sql(_cfg(["arima_plus"]), "arima_plus", _DS)
    assert "INSERT INTO `proj.scale_forecasting.forecast_predictions`" in sql
    assert "@run_id" in sql  # run_id column bound as a parameter, not interpolated
    assert "'arima_plus'" in sql
    assert "'bigquery'" in sql
    assert "DATE(forecast_timestamp)" in sql
    assert "forecast_value" in sql
    assert "prediction_interval_lower_bound" in sql
    assert "prediction_interval_upper_bound" in sql
    assert "ML.FORECAST(MODEL" in sql


def test_forecast_insert_timesfm_uses_ai_forecast_no_model() -> None:
    sql = build_forecast_insert_sql(_cfg(["timesfm"]), "timesfm", _DS)
    assert "AI.FORECAST(" in sql
    assert "ML.FORECAST" not in sql  # TimesFM is serverless — no trained model object
    assert "data_col => 'y'" in sql
    assert "timestamp_col => 'ds'" in sql
    assert "id_cols => ['ts_id']" in sql
    assert "horizon => 28" in sql


def test_forecast_insert_is_true_future_not_held_out() -> None:
    # The final forecast INSERT reads from the all-history model — no held-out cutoff — so it
    # extrapolates beyond MAX(ds). ARIMA_PLUS owns its time axis (ML.FORECAST(horizon) suffices);
    # no future-dates input table is needed for the univariate natives.
    sql = build_forecast_insert_sql(_cfg(["arima_plus"]), "arima_plus", _DS)
    assert "DATE_SUB(MAX(ds)" not in sql
    # TimesFM forecasts from all history too (no ds <= cutoff bound on its inline history).
    tsql = build_forecast_insert_sql(_cfg(["timesfm"]), "timesfm", _DS)
    assert "DATE_SUB(MAX(ds)" not in tsql


# --- fold plan -----------------------------------------------------------------


def test_fold_plan_mirrors_make_folds_geometry() -> None:
    # back_steps = horizon + (n_folds-1-k)*step, fold 0 = largest step-back (earliest fold),
    # matching backtest.make_folds so native + Python OOF fold ids line up.
    cfg = RunConfig(
        run_name="bq test",
        data={"source_table": "src"},
        models=["arima_plus"],
        backtest={"enabled": True, "n_folds": 3, "horizon": 28, "step": 28},
    )
    assert fold_plan(cfg) == [(0, 84), (1, 56), (2, 28)]


def test_the_native_plans_holdout_is_the_fold_the_python_engines_reserve() -> None:
    # The holdout is a pure function of the config (`backtest.holdout_fold_id`), and the native
    # plan does not carry a role of its own — it just numbers folds the same way. That agreement
    # is the whole reason a run can reserve one fold across two runtimes without comparing dates,
    # so it is asserted here rather than assumed by both sides.
    from scale_forecasting.backtest import holdout_fold_id

    for n_folds in (1, 2, 5):
        cfg = RunConfig(
            run_name="bq test",
            data={"source_table": "src"},
            models=["arima_plus"],
            backtest={"enabled": True, "n_folds": n_folds, "horizon": 28, "step": 28},
        )
        plan = fold_plan(cfg)
        assert plan[-1][0] == holdout_fold_id(cfg)
        # …and it is the newest window, not merely the last row of the list.
        assert plan[-1][1] == min(steps for _k, steps in plan)


def _bt_cfg(**backtest: Any) -> RunConfig:
    return RunConfig(
        run_name="bq test",
        data={"source_table": "src", "series_limit": None},
        models=["arima_plus"],
        backtest={"enabled": True, "n_folds": 3, "horizon": 28, "step": 28, **backtest},
    )


def test_the_native_cutoff_lands_exactly_where_the_python_fold_stops_training() -> None:
    """The parity that makes the embargo one feature rather than two implementations of it.

    Both engines are told "stop training ``gap`` observations before the validation window". The
    Python path says so in positions and the native path in a date offset from ``MAX(ds)``, and the
    two are the same statement exactly when ``back_steps == n - fold.train_end``. Asserting the
    identity over several gaps is cheaper than reasoning about it twice, and it is the assertion
    that fails if either side later grows an off-by-one.
    """
    n = 400
    for gap in (0, 1, 7, 30):
        cfg = _bt_cfg(gap=gap)
        folds = make_folds(n, cfg)
        assert len(folds) == 3  # long enough that none is clamped away
        assert fold_plan(cfg) == [(f.fold_id, n - f.train_end) for f in folds]


def test_a_native_fold_forecasts_across_the_embargo_and_scores_only_what_is_past_it() -> None:
    """BQML's forecast origin is the model's last training date and cannot be moved.

    So a fold under an embargo asks for ``gap + horizon`` steps and throws the first ``gap`` away —
    the same thing `backtest._forecast_validation` does in Python. Dropping them matters here in a
    way it does not there: the eval query *inner joins* the forecast to actuals on the date, so the
    embargo rows would find their actuals and be scored, quietly, as if they were the window.
    """
    sql = build_eval_query(_bt_cfg(gap=3), "arima_plus", _DS, back_steps=31, fold_id=0)
    assert "STRUCT(31 AS horizon" in sql  # gap + backtest.horizon
    assert "WHERE DATE_DIFF(DATE(f.forecast_timestamp), c.cutoff_date, DAY) > 3" in sql
    # …and what survives is numbered from the validation window, matching the Python OOF rows.
    assert "DATE_DIFF(DATE(f.forecast_timestamp), c.cutoff_date, DAY) - 3 AS horizon_step" in sql


def test_without_an_embargo_the_eval_query_is_byte_for_byte_what_it_always_was() -> None:
    """`gap=0` is the default, so the whole shipped corpus runs down this branch."""
    sql = build_eval_query(_bt_cfg(), "arima_plus", _DS, back_steps=28, fold_id=0)
    assert "STRUCT(28 AS horizon" in sql
    assert "WHERE DATE_DIFF" not in sql
    assert "DATE_DIFF(DATE(f.forecast_timestamp), c.cutoff_date, DAY) AS horizon_step" in sql


def test_a_native_sliding_window_is_window_wide_not_min_train_wide() -> None:
    cfg = _bt_cfg(scheme="sliding", min_train=180, window=60)
    sql = build_create_model_sql(cfg, "arima_plus", _DS, back_steps=28, fold_id=0)
    # lower bound = cutoff - window = MAX(ds) - (28 + 60), not - (28 + 180)
    assert "`ds` > (SELECT DATE_SUB(MAX(`ds`), INTERVAL 88 DAY)" in sql


def test_fold_create_and_drop_target_the_same_object() -> None:
    # Every fold trains a fold-suffixed object; the matching DROP must name that exact object so
    # backtest runs leave no orphaned sf_model_*_f{k} models behind.
    cfg = _cfg(["arima_plus"])
    create = build_fold_create_statements(cfg, "arima_plus", _DS, fold_id=1, back_steps=56)
    drop = build_fold_drop_statements(cfg, "arima_plus", _DS, fold_id=1)
    assert len(create) == 1 and len(drop) == 1
    obj = model_ref(cfg, "arima_plus", _DS, fold_id=1)
    assert obj in create[0] and obj in drop[0]
    assert drop[0].startswith("DROP MODEL IF EXISTS ")  # safe if the fold CREATE failed


def test_fold_drop_never_targets_the_final_model() -> None:
    # The final true-future model (fold_id=None) backs forecast_predictions and must survive; only
    # fold-suffixed objects are dropped.
    cfg = _cfg(["arima_plus"])
    final_obj = model_ref(cfg, "arima_plus", _DS)  # no fold suffix
    for k in range(3):
        drop = build_fold_drop_statements(cfg, "arima_plus", _DS, fold_id=k)
        assert final_obj not in drop[0]
        assert f"_f{k}`" in drop[0]


# --- the trained horizon: every model created for at least what its own forecast asks -----
#
# BQML bakes the horizon into the model at CREATE MODEL time and ML.FORECAST cannot exceed it, so a
# CREATE and the FORECAST that reads it are a pair. They were computed by two expressions that
# happened to agree, and an embargo pulled them apart: the fold model was trained for
# `data.horizon` while its own fold asked for `gap + backtest.horizon`. The tests below read the
# numbers back out of the rendered SQL rather than re-deriving them, so nothing here can agree with
# a formula that is itself wrong.

_TRAINED_FOR = re.compile(r"horizon = (\d+)")
_ASKED_FOR = re.compile(r"STRUCT\((\d+) AS horizon")


@pytest.mark.parametrize(
    ("data_horizon", "backtest_horizon", "gap", "n_folds"),
    [
        (28, 28, 0, 3),
        (28, 28, 3, 3),
        (7, 28, 0, 2),
        (28, 7, 14, 2),
        (14, 14, 30, 1),
        (90, 10, 5, 4),
    ],
)
def test_every_native_model_is_created_for_at_least_what_its_forecast_asks(
    data_horizon: int, backtest_horizon: int, gap: int, n_folds: int
) -> None:
    """The pairing, checked statement by statement over a matrix of the four horizon knobs.

    Two pairs exist per run: each fold's CREATE MODEL with the ML.FORECAST inside its eval query,
    and the final CREATE MODEL with the ML.FORECAST inside the forecast INSERT. A trained horizon
    below what its own partner asks for is not a worse forecast — BigQuery refuses the query, after
    the run has provisioned and started.
    """
    cfg = RunConfig(
        run_name="bq test",
        data={"source_table": "src", "series_limit": None, "horizon": data_horizon},
        models=["arima_plus"],
        backtest={
            "enabled": True,
            "n_folds": n_folds,
            "horizon": backtest_horizon,
            "step": 28,
            "gap": gap,
            "min_train": 30,
        },
    )
    plan = fold_plan(cfg)
    assert plan, "the geometry must produce folds or this proves nothing"

    for fold_id, back_steps in plan:
        create = build_fold_create_statements(
            cfg, "arima_plus", _DS, fold_id=fold_id, back_steps=back_steps
        )[0]
        evaluate = build_eval_query(cfg, "arima_plus", _DS, back_steps=back_steps, fold_id=fold_id)
        trained = int(_TRAINED_FOR.search(create).group(1))  # type: ignore[union-attr]
        asked = int(_ASKED_FOR.search(evaluate).group(1))  # type: ignore[union-attr]
        assert trained >= asked, f"fold {fold_id} trained for {trained}, asked for {asked}"

    final_create = build_create_model_sql(cfg, "arima_plus", _DS)
    final_insert = build_forecast_insert_sql(cfg, "arima_plus", _DS)
    trained = int(_TRAINED_FOR.search(final_create).group(1))  # type: ignore[union-attr]
    asked = int(_ASKED_FOR.search(final_insert).group(1))  # type: ignore[union-attr]
    assert trained >= asked
    # …and the final model is trained for the forecast the run ships, not for the folds' request.
    assert trained == data_horizon


def test_a_fold_model_is_trained_across_the_embargo_and_the_final_model_is_not() -> None:
    """The two askers want different numbers, which is why one shared constant was not enough.

    A fold reaches across the embargo because its origin is its last training date; the final model
    forecasts from the end of history, where no embargo applies. Training everything at
    `data.horizon` is what broke, and training everything at `gap + backtest.horizon` would waste
    the final model's horizon on steps nobody ships.
    """
    cfg = _bt_cfg(gap=3)  # data.horizon 28, backtest.horizon 28
    fold_create = build_create_model_sql(cfg, "arima_plus", _DS, back_steps=31, fold_id=0)
    final_create = build_create_model_sql(cfg, "arima_plus", _DS)
    assert "horizon = 31" in fold_create
    assert "horizon = 28" in final_create


def test_timesfm_is_asked_across_the_embargo_too_though_it_trains_nothing() -> None:
    """AI.FORECAST has no ceiling to exceed, but it must still cover the discarded prefix."""
    cfg = RunConfig(
        run_name="bq test",
        data={"source_table": "src", "series_limit": None},
        models=["timesfm"],
        backtest={"enabled": True, "n_folds": 3, "horizon": 28, "step": 28, "gap": 3},
    )
    sql = build_eval_query(cfg, "timesfm", _DS, back_steps=31, fold_id=0)
    assert "horizon => 31" in sql
    assert "horizon => 28" in build_forecast_insert_sql(cfg, "timesfm", _DS)


def test_timesfm_has_no_fold_create_or_drop() -> None:
    # TimesFM trains no model object (AI.FORECAST reads history directly), so it has neither a fold
    # CREATE nor a DROP — nothing to clean up.
    cfg = _cfg(["timesfm"])
    assert build_fold_create_statements(cfg, "timesfm", _DS, fold_id=0, back_steps=28) == []
    assert build_fold_drop_statements(cfg, "timesfm", _DS, fold_id=0) == []


# --- eval + history read-back --------------------------------------------------


def test_eval_query_joins_fold_forecast_to_actuals_with_intervals() -> None:
    sql = build_eval_query(_cfg(["arima_plus"]), "arima_plus", _DS, back_steps=28, fold_id=0)
    assert "AS y_true" in sql
    assert "AS yhat" in sql
    assert "AS yhat_lower" in sql and "AS yhat_upper" in sql
    assert "JOIN `proj.scale_forecasting.source_series_native`" in sql
    assert "DATE(f.forecast_timestamp)" in sql
    # Fold eval reads the fold-suffixed model over its held-out window (ds <= cutoff).
    assert "_f0`" in sql


def test_history_query_is_all_history() -> None:
    # MASE/RMSSE scale comes from the full series history (natives train on all of it), so the
    # history read is no longer clipped to a pre-cutoff window.
    sql = build_history_query(_cfg(["arima_plus"], series_limit=None), _DS)
    assert "AS ts_id" in sql and "AS y" in sql
    assert "DATE_SUB(MAX(ds)" not in sql


def test_series_ids_query_lists_the_subset() -> None:
    sql = build_series_ids_query(_cfg(["arima_plus"], series_limit=100), _DS)
    assert "SELECT DISTINCT `ts_id` AS ts_id" in sql
    assert "ORDER BY `ts_id` LIMIT 100" in sql


def test_series_count_query_counts_exactly_what_the_ids_query_lists() -> None:
    """The repair path's denominator. Two queries that disagree would invent or hide missing work.

    Pinned as a shared-fragment property rather than a string comparison: both render the same
    ``series_limit`` subquery and the same snapshot pin, so the only difference is the projection.
    """
    cfg = _cfg(["arima_plus"], series_limit=100)
    from scale_forecasting.engines.bigquery_sql import build_series_count_query

    count = build_series_count_query(cfg, _DS, snapshot_millis=_SNAP_MS)
    ids = build_series_ids_query(cfg, _DS, snapshot_millis=_SNAP_MS)
    assert "SELECT COUNT(DISTINCT `ts_id`) AS n_series" in count
    assert "ORDER BY `ts_id` LIMIT 100" in count
    # Same source, same pin, same subset filter — and the count never orders or lists.
    assert count.count(f"`{_SRC}{_SNAP}") == ids.count(f"`{_SRC}{_SNAP}") == 2
    assert "ORDER BY ts_id;" not in count


def test_series_count_query_drops_the_subset_when_there_is_no_limit() -> None:
    from scale_forecasting.engines.bigquery_sql import build_series_count_query

    sql = build_series_count_query(_cfg(["arima_plus"], series_limit=None), _DS)
    assert "LIMIT" not in sql and "FOR SYSTEM_TIME AS OF" not in sql


# --- series_limit subset -------------------------------------------------------


def test_series_limit_subset_present_and_omitted() -> None:
    limited = build_create_model_sql(_cfg(["arima_plus"], series_limit=100), "arima_plus", _DS)
    assert "ORDER BY `ts_id` LIMIT 100" in limited
    unlimited = build_create_model_sql(_cfg(["arima_plus"], series_limit=None), "arima_plus", _DS)
    assert "LIMIT" not in unlimited


# --- bqml_options / best_params ------------------------------------------------


def test_bqml_options_maps_columns() -> None:
    opts = bqml_options(_cfg(["arima_plus"]), "arima_plus")
    assert opts["model_type"] == "ARIMA_PLUS"
    assert opts["time_series_id_col"] == "ts_id"
    assert opts["time_series_timestamp_col"] == "ds"
    assert opts["time_series_data_col"] == "y"
    assert opts["horizon"] == 28


def test_bqml_options_timesfm_returns_ai_forecast_params() -> None:
    # TimesFM has no CREATE MODEL, but run() still stamps best_params for every model — so
    # bqml_options must resolve for it (not KeyError) and describe the AI.FORECAST call instead.
    opts = bqml_options(_cfg(["timesfm"]), "timesfm")
    assert "TimesFM" in opts["model_type"]
    assert opts["id_cols"] == ["ts_id"]
    assert opts["horizon"] == 28
    assert opts["confidence_level"] == 0.8


# --- snapshot ------------------------------------------------------------------


def test_setup_sql_snapshot() -> None:
    cfg = _cfg(
        ["arima_plus", "timesfm"],
        holidays=["US"],
        series_limit=100,
    )
    rendered = "\n\n-- ===== next model =====\n\n".join(
        render_setup_sql(cfg, m, _DS) for m in cfg.models
    )
    if os.environ.get("SF_UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(rendered)
    assert SNAPSHOT.exists(), "snapshot missing; run with SF_UPDATE_SNAPSHOTS=1 to create"
    assert rendered == SNAPSHOT.read_text()


# --- snapshot pinning (FOR SYSTEM_TIME AS OF) ----------------------------------
#
# Every source-table read in a run must time-travel to the one snapshot the run recorded, so all
# jobs read byte-identical input. The clause attaches OUTSIDE the backticks, once per source read;
# model objects and the registry tables are never time-travelled. Default (no snapshot) → no clause.

_SNAP_MS = 1_724_000_000_000
# Leading space + attached right after the source's closing backtick.
_SNAP = f"` FOR SYSTEM_TIME AS OF TIMESTAMP_MILLIS({_SNAP_MS})"
_SRC = "proj.scale_forecasting.source_series_native"


def test_snapshot_clause_absent_by_default() -> None:
    # No snapshot passed → SQL is byte-identical to the pre-snapshot behavior (no time-travel).
    cfg = _cfg(["arima_plus", "timesfm"], series_limit=100)
    for sql in (
        build_series_ids_query(cfg, _DS),
        build_history_query(cfg, _DS),
        build_create_model_sql(cfg, "arima_plus", _DS),
        build_forecast_insert_sql(cfg, "timesfm", _DS),
        build_eval_query(cfg, "arima_plus", _DS, back_steps=28, fold_id=0),
    ):
        assert "FOR SYSTEM_TIME AS OF" not in sql


def test_snapshot_clause_pins_series_ids_and_history_reads() -> None:
    cfg = _cfg(["arima_plus"], series_limit=100)
    # Both builders read the source twice with a limit (outer scan + the series-filter subquery).
    ids = build_series_ids_query(cfg, _DS, snapshot_millis=_SNAP_MS)
    hist = build_history_query(cfg, _DS, snapshot_millis=_SNAP_MS)
    assert ids.count(f"`{_SRC}{_SNAP}") == 2
    assert hist.count(f"`{_SRC}{_SNAP}") == 2


def test_snapshot_clause_pins_create_model_but_not_the_model_object() -> None:
    cfg = _cfg(["arima_plus"], series_limit=100)
    sql = build_create_model_sql(cfg, "arima_plus", _DS, snapshot_millis=_SNAP_MS)
    # Training scan + series-filter subquery both time-travel the source...
    assert sql.count(f"`{_SRC}{_SNAP}") == 2
    # ...and nothing else does: exactly those two source reads carry the clause, so the persisted
    # model object (sf_model_arima_plus_...) is never time-travelled.
    assert "sf_model_arima_plus" in sql
    assert sql.count("FOR SYSTEM_TIME AS OF") == 2


def test_snapshot_clause_pins_timesfm_forecast_source() -> None:
    # TimesFM reads history at forecast time (no CREATE MODEL), so its insert pins the source.
    cfg = _cfg(["timesfm"], series_limit=100)
    sql = build_forecast_insert_sql(cfg, "timesfm", _DS, snapshot_millis=_SNAP_MS)
    assert sql.count(f"`{_SRC}{_SNAP}") == 2  # inner history SELECT + series-filter subquery
    # The registry output table is never time-travelled — the clause follows the source only.
    assert "`proj.scale_forecasting.forecast_predictions` FOR SYSTEM_TIME" not in sql


def test_snapshot_clause_pins_arima_insert_reads_via_model_only() -> None:
    # ARIMA's final forecast reads from the (already-snapshotted) model object, not the source, so
    # its insert has no source read to pin — parity with the pre-snapshot SQL.
    cfg = _cfg(["arima_plus"], series_limit=100)
    sql = build_forecast_insert_sql(cfg, "arima_plus", _DS, snapshot_millis=_SNAP_MS)
    assert "FOR SYSTEM_TIME AS OF" not in sql


def test_snapshot_clause_pins_eval_join_actuals() -> None:
    cfg = _cfg(["arima_plus"], series_limit=100)
    sql = build_eval_query(
        cfg, "arima_plus", _DS, back_steps=28, fold_id=0, snapshot_millis=_SNAP_MS
    )
    # The actuals join reads the source and must time-travel with the rest of the run.
    assert f"`{_SRC}{_SNAP}" in sql
    # Twice, once for each source read: the actuals join and the cutoff-date scalar. Both are
    # reads of the source table, and a cutoff computed off an un-pinned `MAX(ds)` would name a
    # different fold from the one the model was trained for the moment a row lands mid-run.
    assert sql.count(f"`{_SRC}{_SNAP}") == 2
    # ML.FORECAST(MODEL ...) reads the fold model object, which is not time-travelled — so the
    # count above is the *total*: no third occurrence has crept in on the model reference.
    assert sql.count("FOR SYSTEM_TIME AS OF") == 2


def test_snapshot_clause_threads_through_setup_and_fold_builders() -> None:
    cfg = _cfg(["arima_plus"], series_limit=100)
    setup = build_setup_statements(cfg, "arima_plus", _DS, snapshot_millis=_SNAP_MS)
    fold = build_fold_create_statements(cfg, "arima_plus", _DS, 0, 28, snapshot_millis=_SNAP_MS)
    assert any("FOR SYSTEM_TIME AS OF" in s for s in setup)
    assert any(f"`{_SRC}{_SNAP}" in s for s in fold)


def test_history_query_includes_hierarchy_levels_when_enabled() -> None:
    cfg = RunConfig(
        run_name="hier hist test",
        data={"source_table": "source_series_iceberg", "series_limit": 10},
        models=["theta"],
        hierarchy={"enabled": True, "levels": [["region"], ["region", "category"]]},
    )
    sql = build_history_query(cfg, _DS)
    assert "SELECT `ts_id` AS ts_id, `ds` AS ds, `y` AS y, `category`, `region`" in sql


def test_timesfm_version_and_context_window_sql_and_options() -> None:
    from scale_forecasting.dag import check_model_params
    from scale_forecasting.errors import ConfigError

    # Default un-authored: omits `model =>` and `context_window =>` so snapshots stay byte-identical
    default_cfg = _cfg(["timesfm"])
    default_sql = build_forecast_insert_sql(default_cfg, "timesfm", _DS)
    assert "model =>" not in default_sql
    assert "context_window =>" not in default_sql
    assert "model" not in bqml_options(default_cfg, "timesfm")

    # Explicit TimesFM 3.0 shorthand + context_window
    cfg_30 = RunConfig(
        run_name="timesfm 3.0 test",
        data={"source_table": "source_series_native", "series_limit": 10},
        models=["timesfm"],
        model_params={"timesfm": {"version": "3.0", "context_window": 512}},
    )
    check_model_params(cfg_30)
    sql_30 = build_forecast_insert_sql(cfg_30, "timesfm", _DS)
    assert "model => 'TimesFM 3.0'" in sql_30
    assert "context_window => 512" in sql_30
    opts_30 = bqml_options(cfg_30, "timesfm")
    assert opts_30["model"] == "TimesFM 3.0"
    assert opts_30["context_window"] == 512

    # Explicit TimesFM 2.0 full name
    cfg_20 = RunConfig(
        run_name="timesfm 2.0 test",
        data={"source_table": "source_series_native", "series_limit": 10},
        models=["timesfm"],
        model_params={"timesfm": {"model": "TimesFM 2.0", "context_window": 1024}},
    )
    check_model_params(cfg_20)
    sql_20 = build_forecast_insert_sql(cfg_20, "timesfm", _DS)
    assert "model => 'TimesFM 2.0'" in sql_20
    assert "context_window => 1024" in sql_20

    # Invalid version rejected at plan time
    bad_ver = RunConfig(
        run_name="bad ver",
        data={"source_table": "source_series_native"},
        models=["timesfm"],
        model_params={"timesfm": {"version": "9.9"}},
    )
    with pytest.raises(ConfigError, match="supported versions"):
        check_model_params(bad_ver)

    # Invalid context_window for TimesFM 3.0 (> 2048 or not a multiple of 32)
    bad_ctx_30 = RunConfig(
        run_name="bad ctx 3.0",
        data={"source_table": "source_series_native"},
        models=["timesfm"],
        model_params={"timesfm": {"version": "3.0", "context_window": 4096}},
    )
    with pytest.raises(ConfigError, match="multiple of 32 between 64 and 2048"):
        check_model_params(bad_ctx_30)

    # Horizon > 1024 rejected for TimesFM 3.0
    bad_hor_30 = RunConfig(
        run_name="bad hor 3.0",
        data={"source_table": "source_series_native", "horizon": 1500},
        models=["timesfm"],
        model_params={"timesfm": {"version": "TimesFM 3.0"}},
    )
    with pytest.raises(ConfigError, match="maximum horizon of 1024"):
        check_model_params(bad_hor_30)


def test_build_forecast_insert_sql_and_score_fold_apply_output_constraints() -> None:
    import pandas as pd

    from scale_forecasting.engines.bigquery_engine import _score_fold

    cfg = RunConfig(
        run_name="bq output constraints test",
        data={"source_table": "source_series_native", "horizon": 14},
        models=["arima_plus"],
        output={
            "floor": 0.0,
            "cap": 5000.0,
            "integer_rounding": "cumulative_round",
        },
    )
    sql = build_forecast_insert_sql(cfg, "arima_plus", _DS)
    assert "GREATEST(LEAST(forecast_value, 5000.0), 0.0) AS _val_c" in sql
    assert "ROUND(SUM(_val_c) OVER (PARTITION BY `ts_id` ORDER BY forecast_timestamp))" in sql
    assert "LEAST(_lo_r, _yhat_r), GREATEST(_hi_r, _yhat_r)" in sql

    cfg_round = cfg.model_copy(
        update={"output": cfg.output.model_copy(update={"integer_rounding": "round"})}
    )
    sql_round = build_forecast_insert_sql(cfg_round, "arima_plus", _DS)
    assert "ROUND(_val_c) AS _yhat_r" in sql_round

    eval_df = pd.DataFrame(
        {
            "ts_id": ["s0", "s0", "s0"],
            "forecast_date": pd.date_range("2025-01-01", periods=3, freq="D").date,
            "y_true": [10.0, 20.0, 30.0],
            "yhat": [-5.4, 12.4, 5200.6],
            "yhat_lower": [-28.9, 5.2, 4900.1],
            "yhat_upper": [4.3, 18.8, 5500.9],
            "cutoff_date": [pd.Timestamp("2024-12-31").date()] * 3,
            "horizon_step": [1, 2, 3],
        }
    )
    oof_rows, _ = _score_fold(eval_df, {}, run_id="r1", model_name="arima_plus", fold_id=1, cfg=cfg)
    assert [r["yhat"] for r in oof_rows] == [0.0, 12.0, 5000.0]
    assert oof_rows[0]["yhat_raw"] == pytest.approx(-5.4)
    for r in oof_rows:
        assert 0.0 <= r["yhat_lower"] <= r["yhat"] <= r["yhat_upper"] <= 5000.0


def test_arima_plus_xreg_and_explain_forecast_sql() -> None:
    from scale_forecasting.engines.bigquery_sql import build_explain_forecast_query

    cfg = _cfg(
        [
            "arima_plus",
            "arima_plus@cov_promo_flag",
            "arima_plus@cov_drop_price_index",
            "arima_plus@univariate",
            "timesfm",
        ],
        exog=["is_holiday", "promo_flag", "price_index"],
    )
    opts_xreg = bqml_options(cfg, "arima_plus")
    opts_uni = bqml_options(cfg, "arima_plus@univariate")
    assert opts_xreg["model_type"] == "ARIMA_PLUS_XREG"
    assert opts_uni["model_type"] == "ARIMA_PLUS"

    create_xreg = build_create_model_sql(cfg, "arima_plus", _DS)
    assert "model_type = 'ARIMA_PLUS_XREG'" in create_xreg
    assert "SELECT `ts_id`, `ds`, `y`, `is_holiday`, `promo_flag`, `price_index`" in create_xreg

    create_single = build_create_model_sql(cfg, "arima_plus@cov_promo_flag", _DS)
    assert "model_type = 'ARIMA_PLUS_XREG'" in create_single
    assert "SELECT `ts_id`, `ds`, `y`, `promo_flag`\n" in create_single
    assert "price_index" not in create_single

    create_drop = build_create_model_sql(cfg, "arima_plus@cov_drop_price_index", _DS)
    assert "model_type = 'ARIMA_PLUS_XREG'" in create_drop
    assert "SELECT `ts_id`, `ds`, `y`, `is_holiday`, `promo_flag`\n" in create_drop
    assert ", `price_index`" not in create_drop

    create_uni = build_create_model_sql(cfg, "arima_plus@univariate", _DS)
    assert "model_type = 'ARIMA_PLUS'" in create_uni
    assert "promo_flag" not in create_uni

    insert_xreg = build_forecast_insert_sql(cfg, "arima_plus", _DS)
    assert "explanations, created_at" in insert_xreg
    assert "ML.FORECAST(MODEL" in insert_xreg
    assert "ML.EXPLAIN_FORECAST(MODEL" in insert_xreg
    assert "attribution_promo_flag" in insert_xreg
    assert "attribution_price_index" in insert_xreg
    assert "GENERATE_ARRAY(1, 28)" in insert_xreg

    eval_xreg = build_eval_query(cfg, "arima_plus", _DS, back_steps=56, fold_id=0)
    expected_xreg = (
        "SELECT `ts_id`, `ds`, `is_holiday`, `promo_flag`, `price_index` "
        "FROM `proj.scale_forecasting.source_series_native`"
    )
    assert expected_xreg in eval_xreg
    assert "`ds` <= (SELECT DATE_SUB(MAX(`ds`), INTERVAL 28 DAY)" in eval_xreg

    explain_xreg = build_explain_forecast_query(cfg, "arima_plus", _DS)
    assert explain_xreg is not None
    assert "ML.EXPLAIN_FORECAST(MODEL" in explain_xreg
    assert "WHERE time_series_type = 'forecast'" in explain_xreg
    assert "`is_holiday`, `promo_flag`, `price_index`" in explain_xreg

    explain_uni = build_explain_forecast_query(cfg, "arima_plus@univariate", _DS)
    assert explain_uni is not None
    assert "ML.EXPLAIN_FORECAST(MODEL" in explain_uni
    assert "promo_flag" not in explain_uni

    assert build_explain_forecast_query(cfg, "timesfm", _DS) is None


def test_arima_plus_xreg_alias_and_arima_plus_model_params() -> None:
    from scale_forecasting.dag import check_model_params
    from scale_forecasting.errors import ConfigError

    # Pairing `arima_plus` and `arima_plus_xreg` pins `arima_plus` to univariate ARIMA_PLUS
    # and normalizes `arima_plus_xreg` -> `arima_plus@xreg` (`ARIMA_PLUS_XREG`).
    cfg_both = RunConfig(
        run_name="arima plus and xreg side by side",
        data={"source_table": "source_series_covariates_native", "series_limit": 10},
        models=["arima_plus", "arima_plus_xreg"],
        features={"future_covariates": ["is_holiday", "promo_flag", "price_index"]},
        model_params={
            "arima_plus": {
                "auto_arima_max_order": 3,
                "auto_arima_min_order": 1,
                "clean_spikes_and_dips": True,
                "adjust_step_changes": True,
                "decompose_time_series": True,
                "holiday_region": ["US", "GB"],
                "seasonalities": ["WEEKLY", "YEARLY"],
                "time_series_length_fraction": 0.8,
                "min_time_series_length": 30,
                "max_time_series_length": 730,
                "trend_smoothing_window_size": 7,
            },
            "arima_plus_xreg": {
                "auto_arima_max_order": 4,
            },
        },
    )
    assert cfg_both.models == ["arima_plus", "arima_plus@xreg"]
    check_model_params(cfg_both)

    opts_uni = bqml_options(cfg_both, "arima_plus")
    opts_xreg = bqml_options(cfg_both, "arima_plus@xreg")
    assert opts_uni["model_type"] == "ARIMA_PLUS"
    assert opts_uni["auto_arima_max_order"] == 3
    assert opts_xreg["model_type"] == "ARIMA_PLUS_XREG"
    assert opts_xreg["auto_arima_max_order"] == 4

    sql_uni = build_create_model_sql(cfg_both, "arima_plus", _DS)
    assert "model_type = 'ARIMA_PLUS'" in sql_uni
    assert "auto_arima_max_order = 3" in sql_uni
    assert "clean_spikes_and_dips = TRUE" in sql_uni
    assert "holiday_region = ['US', 'GB']" in sql_uni
    assert "seasonalities = ['WEEKLY', 'YEARLY']" in sql_uni
    assert "promo_flag" not in sql_uni

    sql_xreg = build_create_model_sql(cfg_both, "arima_plus@xreg", _DS)
    assert "model_type = 'ARIMA_PLUS_XREG'" in sql_xreg
    assert "auto_arima_max_order = 4" in sql_xreg
    assert "SELECT `ts_id`, `ds`, `y`, `is_holiday`, `promo_flag`, `price_index`" in sql_xreg

    # Requesting `arima_plus_xreg` without future covariates fails fast at config load.
    with pytest.raises(
        (ConfigError, ValueError), match="requires at least one known-future covariate"
    ):
        _ = RunConfig(
            run_name="xreg without covs",
            data={"source_table": "source_series_native"},
            models=["arima_plus_xreg"],
        )

    # `forecast_limit_lower_bound` / `forecast_limit_upper_bound` are explicitly forbidden.
    cfg_bad_bounds = RunConfig(
        run_name="bad bqml bounds",
        data={"source_table": "source_series_native"},
        models=["arima_plus"],
        model_params={"arima_plus": {"forecast_limit_lower_bound": 0.0}},
    )
    with pytest.raises(ConfigError, match=r"output\.floor"):
        check_model_params(cfg_bad_bounds)

    # Manual non_seasonal_order / auto_arima=False is explicitly forbidden on multi-series models.
    cfg_bad_manual = RunConfig(
        run_name="bad manual arima",
        data={"source_table": "source_series_native"},
        models=["arima_plus"],
        model_params={"arima_plus": {"auto_arima": False}},
    )
    with pytest.raises(ConfigError, match="time_series_id_col"):
        check_model_params(cfg_bad_manual)


def test_timesfm_multivariate_covariates_and_fallback_sql() -> None:
    from scale_forecasting.dag import check_model_params
    from scale_forecasting.errors import ConfigError

    cfg = RunConfig(
        run_name="timesfm cov test",
        data={"source_table": "source_series_covariates_native", "series_limit": 10, "horizon": 14},
        models=["timesfm", "timesfm@univariate"],
        features={
            "future_covariates": ["is_holiday", "promo_flag", "price_index"],
            "past_covariates": ["temperature"],
        },
    )
    check_model_params(cfg)
    opts_cov = bqml_options(cfg, "timesfm")
    assert opts_cov["model"] == "TimesFM 3.0"
    assert opts_cov["target_cols"] == ["y"]
    assert opts_cov["future_covariate_cols"] == ["is_holiday", "promo_flag", "price_index"]
    assert opts_cov["past_covariate_cols"] == ["temperature"]

    opts_uni = bqml_options(cfg, "timesfm@univariate")
    assert "target_cols" not in opts_uni
    assert "future_covariate_cols" not in opts_uni

    insert_cov = build_forecast_insert_sql(cfg, "timesfm", _DS)
    assert "target_cols => ['y']" in insert_cov
    assert "past_covariate_cols => ['temperature']" in insert_cov
    assert "future_covariate_cols => ['is_holiday', 'promo_flag', 'price_index']" in insert_cov
    assert "model => 'TimesFM 3.0'" in insert_cov
    assert "`y`.value AS forecast_value" in insert_cov
    assert "IF(LOWER(CAST(`is_holiday` AS STRING)) = 'true', 1.0, 0.0)" in insert_cov
    assert "UNION ALL" in insert_cov

    insert_uni = build_forecast_insert_sql(cfg, "timesfm@univariate", _DS)
    assert "data_col => 'y'" in insert_uni
    assert "target_cols" not in insert_uni

    # Explicit TimesFM 2.5 with covariates falls back under on_unsupported_covariates='fallback'
    # and raises under on_unsupported_covariates='error'.
    cfg_25_err = RunConfig(
        run_name="timesfm 2.5 cov error",
        data={"source_table": "source_series_covariates_native", "series_limit": 10},
        models=["timesfm"],
        features={
            "future_covariates": ["promo_flag"],
            "on_unsupported_covariates": "error",
        },
        model_params={"timesfm": {"version": "2.5"}},
    )
    with pytest.raises(ConfigError, match=r"TimesFM 3\.0"):
        check_model_params(cfg_25_err)


def test_arima_diagnostics_and_anomaly_change_point_queries() -> None:
    import pandas as pd

    from scale_forecasting.engines.bigquery_engine import extract_arima_diagnostics
    from scale_forecasting.engines.bigquery_sql import (
        build_arima_coefficients_query,
        build_arima_evaluate_query,
        build_detect_anomalies_query,
        build_detect_change_points_query,
    )

    cfg = _cfg(["arima_plus", "timesfm"], exog=["is_holiday", "promo_flag"], series_limit=10)
    eval_sql = build_arima_evaluate_query(cfg, "arima_plus", _DS)
    coef_sql = build_arima_coefficients_query(cfg, "arima_plus", _DS)
    assert eval_sql is not None and "ML.ARIMA_EVALUATE(MODEL" in eval_sql
    assert coef_sql is not None and "ML.ARIMA_COEFFICIENTS(MODEL" in coef_sql
    assert build_arima_evaluate_query(cfg, "timesfm", _DS) is None
    assert build_arima_coefficients_query(cfg, "timesfm", _DS) is None

    eval_df = pd.DataFrame(
        [
            {
                "ts_id": "s_000000",
                "non_seasonal_p": 2,
                "non_seasonal_d": 1,
                "non_seasonal_q": 1,
                "has_drift": False,
                "log_likelihood": -4120.5,
                "AIC": 8251.0,
                "variance": 120.25,
                "seasonal_periods": ["WEEKLY", "YEARLY"],
                "has_holiday_effect": False,
                "has_spikes_and_dips": True,
                "has_step_changes": True,
                "error_message": "",
            }
        ]
    )
    coef_df = pd.DataFrame(
        [
            {
                "ts_id": "s_000000",
                "ar_coefficients": [],
                "ma_coefficients": [],
                "intercept_or_drift": float("nan"),
                "processed_input": "is_holiday",
                "weight": float("nan"),
                "category_weights": [
                    {"category": "false", "weight": 0.0},
                    {"category": "true", "weight": 38.5735},
                ],
            },
            {
                "ts_id": "s_000000",
                "ar_coefficients": [],
                "ma_coefficients": [],
                "intercept_or_drift": float("nan"),
                "processed_input": "promo_flag",
                "weight": 115.205,
                "category_weights": [],
            },
            {
                "ts_id": "s_000000",
                "ar_coefficients": [0.42, -0.18],
                "ma_coefficients": [-0.65],
                "intercept_or_drift": 0.0,
                "processed_input": None,
                "weight": float("nan"),
                "category_weights": [],
            },
        ]
    )
    diag = extract_arima_diagnostics(eval_df, coef_df)
    assert diag["s_000000"]["non_seasonal_order"] == [2, 1, 1]
    assert diag["s_000000"]["aic"] == 8251.0
    assert diag["s_000000"]["seasonal_periods"] == ["WEEKLY", "YEARLY"]
    assert diag["s_000000"]["ar_coefficients"] == [0.42, -0.18]
    assert diag["s_000000"]["ma_coefficients"] == [-0.65]
    assert diag["s_000000"]["xreg_weights"]["promo_flag"] == 115.205
    assert diag["s_000000"]["xreg_weights"]["is_holiday"] == {"false": 0.0, "true": 38.5735}

    anom_arima = build_detect_anomalies_query(cfg, "arima_plus", _DS, anomaly_prob_threshold=0.98)
    assert "ML.DETECT_ANOMALIES(MODEL" in anom_arima
    assert "0.98 AS anomaly_prob_threshold" in anom_arima

    anom_tf = build_detect_anomalies_query(
        cfg, "timesfm", _DS, anomaly_prob_threshold=0.95, cutoff_back_steps=14
    )
    assert "AI.DETECT_ANOMALIES(" in anom_tf
    assert "anomaly_prob_threshold => 0.95" in anom_tf
    assert "INTERVAL 14 DAY" in anom_tf

    cp_sql = build_detect_change_points_query(cfg, _DS, exclude_gap_edges=True, min_gap_steps=1)
    assert "ML.DETECT_CHANGE_POINTS(" in cp_sql
    assert "WHERE begin_timestamp IS NOT NULL" in cp_sql
    assert "WHERE is_gap_edge = FALSE" in cp_sql


def test_universal_compute_anomalies_and_change_points_across_models_and_past_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np
    import pandas as pd

    from scale_forecasting import (
        Forecaster,
        Registry,
        compute_anomalies,
        compute_change_points,
    )

    dates = pd.date_range("2025-01-01", periods=60, freq="D")
    records: list[dict[str, object]] = []
    for model_type in ("xgboost", "tide", "vertex_tft", "ensemble_champion"):
        for i, d in enumerate(dates):
            base = 100.0 + 10.0 * np.sin(2.0 * np.pi * i / 7.0)
            # Inject an unexplained 50-unit spike at index 25 and +40 regime shift at index 40
            y_val = base + (50.0 if i == 25 else 0.0) + (40.0 if i >= 40 else 0.0)
            records.append(
                {
                    "ts_id": "s_000000",
                    "model_type": model_type,
                    "fold_id": 0 if i < 30 else 1,
                    "forecast_date": d.date(),
                    "y_true": y_val,
                    "yhat": base,
                    "yhat_lower": base - 5.0,
                    "yhat_upper": base + 5.0,
                }
            )
    oof_df = pd.DataFrame.from_records(records)

    # 1. Universal OOF anomaly detection (model_name=None evaluates all models in oof_df)
    anom_default = compute_anomalies(oof_df=oof_df, anomaly_prob_threshold=0.95)
    assert set(anom_default["model_type"].unique()) == {
        "xgboost",
        "tide",
        "vertex_tft",
        "ensemble_champion",
    }
    assert len(anom_default) == 240
    flagged_dates = set(anom_default.loc[anom_default["is_anomaly"], "ds"])
    assert dates[25].date() in flagged_dates

    # Specific Python / AutoML model and model_name="all"
    anom_xgb = compute_anomalies(
        oof_df=oof_df,
        model_name="xgboost",
        anomaly_prob_threshold=0.99,
        anomalies_only=True,
    )
    assert not anom_xgb.empty
    assert set(anom_xgb["model_type"].unique()) == {"xgboost"}
    assert bool(anom_xgb["is_anomaly"].all())

    anom_all = compute_anomalies(oof_df=oof_df, model_name="all", anomaly_prob_threshold=0.95)
    assert set(anom_all["model_type"].unique()) == {
        "xgboost",
        "tide",
        "vertex_tft",
        "ensemble_champion",
    }

    # 2. Forward forecast + newly arrived actuals anomaly detection
    fut_dates = pd.date_range("2025-03-02", periods=7, freq="D")
    pred_df = pd.DataFrame(
        {
            "ts_id": ["s_000000"] * 7,
            "model_type": ["xgboost"] * 7,
            "forecast_date": fut_dates.date,
            "yhat": [100.0] * 7,
            "yhat_lower": [92.0] * 7,
            "yhat_upper": [108.0] * 7,
        }
    )
    actuals_df = pd.DataFrame(
        {
            "ts_id": ["s_000000"] * 7,
            "ds": fut_dates.date,
            "y": [100.0, 101.0, 99.0, 165.0, 100.0, 98.0, 101.0],
        }
    )
    anom_live = compute_anomalies(
        predictions_df=pred_df,
        actuals_df=actuals_df,
        oof_df=oof_df,
        model_name="xgboost",
        anomalies_only=True,
    )
    assert len(anom_live) == 1
    assert anom_live.iloc[0]["ds"] == fut_dates[3].date()

    # 3. Model-free STL anomaly detection on raw series
    raw_series_df = oof_df.loc[
        oof_df["model_type"] == "xgboost", ["ts_id", "forecast_date", "y_true"]
    ].rename(columns={"forecast_date": "ds", "y_true": "y"})
    anom_stl = compute_anomalies(
        series_df=raw_series_df,
        model_name="stl",
        anomaly_prob_threshold=0.99,
        anomalies_only=True,
    )
    assert not anom_stl.empty
    assert set(anom_stl["model_type"].unique()) == {"stl"}

    # 4. Universal change-point detection on model residuals (oof_df) and raw series
    cp_xgb = compute_change_points(oof_df=oof_df, model_name="xgboost")
    assert len(cp_xgb) == 1
    assert set(cp_xgb["model_type"].unique()) == {"xgboost"}
    # The detected window brackets the regime shift at index 40 (not the 1-day spike at 25)
    assert cp_xgb.iloc[0]["begin_date"] <= dates[40].date() <= cp_xgb.iloc[0]["end_date"]

    cp_raw = compute_change_points(series_df=raw_series_df, model_name="raw")
    assert len(cp_raw) >= 1
    assert set(cp_raw["model_type"].unique()) == {"raw"}
    assert any(
        row["begin_date"] <= dates[40].date() <= row["end_date"] for _, row in cp_raw.iterrows()
    )

    # 5. Past-run routing via Forecaster.detect_anomalies_df / detect_change_points_df and Registry
    from scale_forecasting.registry import reads as reg_reads

    past_cfg = _cfg(["xgboost", "tide"], series_limit=10)
    monkeypatch.setattr(
        reg_reads, "read_run_config", lambda run_id, settings=None: past_cfg.model_dump(mode="json")
    )
    monkeypatch.setattr(
        reg_reads,
        "read_oof",
        lambda run_id, ts_ids=None, models=None, limit=10000, settings=None: [
            r for r in records if (models is None or r["model_type"] in models)
        ],
    )
    monkeypatch.setattr(
        reg_reads,
        "read_predictions",
        lambda run_id, ts_ids=None, models=None, limit=10000, settings=None: pred_df.to_dict(
            orient="records"
        ),
    )

    f = Forecaster(past_cfg)
    past_anom = f.detect_anomalies_df(
        "past-run-123456789abc", model_name="tide", anomalies_only=True
    )
    assert not past_anom.empty
    assert set(past_anom["model_type"].unique()) == {"tide"}

    past_cp = f.detect_change_points_df("past-run-123456789abc", model_name="xgboost")
    assert len(past_cp) == 1
    assert set(past_cp["model_type"].unique()) == {"xgboost"}

    reg = Registry()
    reg_anom = reg.detect_anomalies_df(
        "past-run-123456789abc", model_name="ensemble_champion", anomalies_only=True
    )
    assert not reg_anom.empty
    assert set(reg_anom["model_type"].unique()) == {"ensemble_champion"}

    reg_cp = reg.detect_change_points_df("past-run-123456789abc", model_name="tide")
    assert len(reg_cp) == 1
    assert set(reg_cp["model_type"].unique()) == {"tide"}
