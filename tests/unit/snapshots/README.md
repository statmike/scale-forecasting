# Golden Snapshots (`tests/unit/snapshots/`)

This directory stores eight golden reference files that turn silent SQL, `run_id`, or numerical drift into explicit diffs during code review. Four files pin generated BigQuery Data Definition Language (DDL) and query shapes, and four files pin deterministic run identities and model outputs across refactoring boundaries.

```mermaid
flowchart TD
    snap["tests/unit/snapshots/<br/>8 Golden Reference Files"]

    sql["SQL Generator Snapshots<br/>ddl_deployment · ddl_drop<br/>views · bigquery_native"]
    hist["Pre-Break Historical Record<br/>run_ids_prebreak.json<br/>golden_panel_prebreak.json"]
    curr["Active Identity & Output Pins<br/>run_ids.json<br/>golden_panel.json"]

    t_sql["Verified verbatim by<br/>test_ddl · test_views<br/>test_bigquery_sql"]
    t_id["Verified by<br/>test_prebreak_snapshots.py<br/>(--write updates active pair only)"]

    snap --> sql & hist & curr
    sql --> t_sql
    hist & curr --> t_id
```

---

## Snapshot Inventory

Each file below is paired with the unit test that enforces it and its update policy:

| File | Verifying Test | What It Pins & Update Policy |
| :--- | :--- | :--- |
| [`ddl_deployment.sql`](./ddl_deployment.sql) | [`test_ddl.py`](../test_ddl.py) | Exact rendered BigQuery `CREATE TABLE` DDL for deployment; review every diff before updating. |
| [`ddl_drop.sql`](./ddl_drop.sql) | [`test_ddl.py`](../test_ddl.py) | Exact rendered BigQuery `DROP TABLE` teardown DDL; review every diff before updating. |
| [`views.sql`](./views.sql) | [`test_views.py`](../test_views.py) | Exact rendered SQL for all **11 analytical SQL views**; catches unintended schema or aggregation changes. |
| [`bigquery_native.sql`](./bigquery_native.sql) | [`test_bigquery_sql.py`](../test_bigquery_sql.py) | Exact rendered BigQuery ML query shapes for native models (`arima_plus`, `timesfm`). |
| [`run_ids_prebreak.json`](./run_ids_prebreak.json) | [`test_prebreak_snapshots.py`](../test_prebreak_snapshots.py) | Immutable historical `run_id` digests recorded before the planned identity break; `--write` never modifies this file. |
| [`golden_panel_prebreak.json`](./golden_panel_prebreak.json) | [`test_prebreak_snapshots.py`](../test_prebreak_snapshots.py) | Immutable historical numerical outputs recorded before the planned identity break; restore from git if lost. |
| [`run_ids.json`](./run_ids.json) | [`test_prebreak_snapshots.py`](../test_prebreak_snapshots.py) | Active deterministic `<slug>-<12hex>` `run_id` digests for shipped configs; fails on any unintended hash shift. |
| [`golden_panel.json`](./golden_panel.json) | [`test_prebreak_snapshots.py`](../test_prebreak_snapshots.py) | Active numerical forecast outputs on the golden panel; fails on any unintended math change. |

---

## Regenerating Active Snapshots

Only regenerate the active identity and output pair (`run_ids.json`, `golden_panel.json`) after reading the docstring in [`test_prebreak_snapshots.py`](../test_prebreak_snapshots.py) and confirming that an intentional contract change occurred — regenerating to silence an unexplained red test discards the regression signal:

```bash
uv run python tests/unit/test_prebreak_snapshots.py --write
```
