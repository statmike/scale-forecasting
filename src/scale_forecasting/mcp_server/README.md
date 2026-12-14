# `mcp_server` (`src/scale_forecasting/mcp_server/`)

Model Context Protocol (MCP) JSON-RPC 2.0 server subpackage.

```mermaid
flowchart TD
    INIT["__init__.py (Public Facade)"]
    M0["catalogs.py"]
    M1["framing.py"]
    M2["handlers_auto.py"]
    M3["handlers_bq_agent.py"]
    M4["handlers_catalog.py"]
    M5["handlers_planning.py"]
    M6["handlers_playground.py"]
    M7["handlers_registry.py"]
    M8["handlers_similarity.py"]
    M9["handlers_workbench.py"]
    M10["server.py"]
    M11["tool_specs.py"]
    M12["tool_specs_auto.py"]
    M13["tool_specs_workbench.py"]
    M14["validation.py"]
    M0 --> M4
    M0 --> M10
    M1 --> M0
    M1 --> M10
    M2 --> M10
    M3 --> M10
    M4 --> M10
    M5 --> M10
    M6 --> M10
    M7 --> M10
    M8 --> M10
    M9 --> M10
    M11 --> M10
    M12 --> M11
    M13 --> M11
    M14 --> M2
    M14 --> M4
    M14 --> M5
    M14 --> M6
    M14 --> M7
    M14 --> M8
    M14 --> M9
    M14 --> M10
    M10 --> INIT
```

## Modules in This Subpackage

| File | Role |
| :--- | :--- |
| [`__init__.py`](./__init__.py) | Model Context Protocol (MCP) JSON-RPC 2.0 server subpackage. |
| [`catalogs.py`](./catalogs.py) | MCP resource catalog builders and ``resources/read`` dispatcher. |
| [`framing.py`](./framing.py) | Strict RFC 8259 JSON serialization, bounded stdio framing, and stderr isolation. |
| [`handlers_auto.py`](./handlers_auto.py) | MCP handlers for ``build_auto_config`` and ``run_auto_forecast``. |
| [`handlers_bq_agent.py`](./handlers_bq_agent.py) | MCP handler for ``ask_forecast_registry`` with strict ``--allow-launch`` gating. |
| [`handlers_catalog.py`](./handlers_catalog.py) | MCP handlers for environment probing, catalogs, config schema, and dry-run validation. |
| [`handlers_planning.py`](./handlers_planning.py) | MCP handler for ``plan_execution`` (dry-run, Airflow emission, feasibility, quota, stage). |
| [`handlers_playground.py`](./handlers_playground.py) | MCP handler for offline ``run_playground`` execution and workbench enrichments. |
| [`handlers_registry.py`](./handlers_registry.py) | MCP handlers for ``inspect_registry``, ``review_run``, and ``launch_or_repair_run``. |
| [`handlers_similarity.py`](./handlers_similarity.py) | MCP handler and public API for multi-modal ``compute_time_series_similarity``. |
| [`handlers_workbench.py`](./handlers_workbench.py) | MCP handlers for standalone workbench and prescriptive optimization tools. |
| [`server.py`](./server.py) | JSON-RPC 2.0 Model Context Protocol (MCP) server and stdio CLI entrypoint. |
| [`tool_specs.py`](./tool_specs.py) | Zero-dependency MCP resource & tool specification registry (Layer-0 leaf). |
| [`tool_specs_auto.py`](./tool_specs_auto.py) | Declarative MCP JSON Schema definitions for Auto-Forecaster, similarity, and BQ agent tools. |
| [`tool_specs_workbench.py`](./tool_specs_workbench.py) | Declarative MCP JSON Schema definitions for playground, review, and clearance tools. |
| [`validation.py`](./validation.py) | Workspace-confined path validation and RunConfig input parsing for MCP tools. |
